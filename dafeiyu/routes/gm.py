from __future__ import annotations

import hmac
import logging
import time
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from pydantic import BaseModel, ConfigDict, Field

from dafeiyu import __version__
from dafeiyu.domain.consolidation import DiaryNotReady
from dafeiyu.domain.image import image_type
from dafeiyu.integrations.feishu_client import DeliveryRejected

log = logging.getLogger("dafeiyu")
JOURNAL_LIMIT = 200


def require_gm(req: Request, x_gm_token: Annotated[str, Header()] = "") -> None:
    expected = req.app.state.container.config.gm_token
    if not expected:
        raise HTTPException(403, "管理功能未启用，请配置独立的 GM_TOKEN")
    if not hmac.compare_digest(x_gm_token.encode(), expected.encode()):
        raise HTTPException(401, "管理口令不正确")


router = APIRouter(prefix="/gm", dependencies=[Depends(require_gm)])


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: int = Field(gt=0, strict=True)


class SpeakRequest(Target):
    trigger: str = Field(default="", max_length=2000)


class ScheduledRequest(Target):
    mark: bool = False


class TextRequest(Target):
    text: str = Field(min_length=1, max_length=10000)


class NameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(max_length=80)


class GroupStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool


async def target(req: Request, conversation_id: int, *, local=False) -> tuple[int, str]:
    conversations = req.app.state.container.conversation_repo
    row, _ = await conversations.resolve_conversation(conversation_id)
    if row is None:
        raise HTTPException(404, "会话不存在，请刷新会话列表")
    if not local and not await conversations.is_active_group(conversation_id, row["chat_id"]):
        raise HTTPException(409, "该会话未确认是群聊或已停用")
    return row["id"], row["chat_id"]


@router.get("/overview")
async def overview(req: Request):
    c = req.app.state.container
    return {
        "version": __version__,
        "name": c.config.character_name,
        "icon": c.config.character_icon,
        "style_ready": c.services.style.ready,
        "style_failed": c.services.style.initialization_error is not None,
        "memory_index": await c.memory_repo.embedding_status(),
        "scheduled_events": [
            {"kind": e["kind"], "name": e["name"], "hour": e["hour"]}
            for e in c.config.scheduled_events
        ],
        "timezone_offset_hours": c.config.proactive_tz_offset_hours,
        "image_generation_enabled": bool(c.config.image_model),
    }


@router.get("/help")
async def help_info():
    return {
        "version": __version__,
        "auth": "X-GM-Token header",
        "target": "conversation_id",
        "read": ["overview", "conversations", "state", "messages", "memories", "journal"],
        "actions": ["text", "image", "speak", "dream", "diary", "tick", "tick-all"],
        "group_status": "PATCH /gm/conversations/{conversation_id}/enabled",
        "campaigns": "GET or POST /gm/campaigns",
        "house": "POST /gm/conversations/{conversation_id}/house",
        "interaction_metrics": "GET /gm/conversations/{conversation_id}/interaction-metrics",
        "campaign_metrics": "GET /gm/conversations/{conversation_id}/campaign-metrics",
        "voice_usage": "GET /gm/conversations/{conversation_id}/voice-usage",
        "receipts": "GET /gm/conversations/{conversation_id}/deliveries",
        "stickers": "GET /gm/conversations/{conversation_id}/stickers",
    }


@router.get("/conversations")
async def conversations(req: Request):
    return {"conversations": await req.app.state.container.conversation_repo.get_gm_conversations()}


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(req: Request, conversation_id: int, body: NameRequest):
    await target(req, conversation_id, local=True)
    await req.app.state.container.conversation_repo.rename(conversation_id, body.title.strip())
    return {"ok": True, "message": "会话名称已保存"}


@router.patch("/conversations/{conversation_id}/enabled")
async def set_group_enabled(req: Request, conversation_id: int, body: GroupStatus):
    _, chat = await target(req, conversation_id, local=True)
    container = req.app.state.container
    repo = container.conversation_repo
    if body.enabled:
        kind = await container.system_repo.get_sys_cache(f"chat_type:{conversation_id}")
        if kind == "disabled" and not await container.services.events.membership(chat):
            raise HTTPException(409, "无法确认机器人仍在群中，请核对后重试")
    if not await repo.set_group_enabled(conversation_id, body.enabled):
        raise HTTPException(409, "仅可更改已确认群聊的启用状态")
    return {"ok": True, "group_enabled": body.enabled}


@router.get("/state")
async def state(req: Request, conversation_id: int = Query(gt=0)):
    await target(req, conversation_id, local=True)
    return {
        "conversation_id": conversation_id,
        "state": await req.app.state.container.conversation_repo.load_conversation_state(
            conversation_id
        ),
        "scheduled": await req.app.state.container.services.scheduled.status(conversation_id),
    }


@router.get("/messages")
async def messages(
    req: Request,
    conversation_id: int = Query(gt=0),
    limit: int = Query(default=60, ge=1, le=200),
    before_id: int | None = Query(default=None, gt=0),
):
    await target(req, conversation_id, local=True)
    rows = await req.app.state.container.message_repo.recent_messages(
        conversation_id, limit, before_id=before_id
    )
    return {"messages": rows, "has_more": len(rows) == limit}


@router.get("/memories")
async def memories(
    req: Request,
    conversation_id: int = Query(gt=0),
    limit: int = Query(default=50, ge=1, le=200),
    before_id: int | None = Query(default=None, gt=0),
):
    await target(req, conversation_id, local=True)
    rows = await req.app.state.container.memory_repo.list_cards(
        conversation_id, limit, before_id=before_id
    )
    return {"memories": rows, "has_more": len(rows) == limit}


@router.get("/journal")
async def journal(req: Request, conversation_id: int = Query(gt=0)):
    """Read-only: recorded diary/dream sends plus the saved diary draft; never generates."""
    c = req.app.state.container
    await target(req, conversation_id, local=True)
    entries = await c.message_repo.published_journal(conversation_id, JOURNAL_LIMIT)
    for entry in entries:
        entry["date"] = c.state_domain.local_date_hour(entry["ts"])[0]
    draft = await c.services.memory.identities.diary_draft(conversation_id)
    if (
        draft
        and draft.get("text")
        and not any(
            e["kind"] == "diary" and e["date"] == draft["date"] and e["text"] == draft["text"]
            for e in entries
        )
    ):
        entries.insert(
            0,
            {
                "kind": "diary",
                "status": "draft",
                "ready": bool(draft.get("ready")),
                "date": draft["date"],
                "ts": None,
                "text": draft["text"],
                "card": None,
            },
        )
    return {"entries": entries, "limit": JOURNAL_LIMIT}


@router.get("/journal/image")
async def journal_image(
    req: Request, conversation_id: int = Query(gt=0), card_id: str = Query(max_length=64)
):
    c = req.app.state.container
    await target(req, conversation_id)
    image_key = await c.message_repo.card_image_key(conversation_id, card_id)
    if not image_key:
        raise HTTPException(404, "这张卡片没有记录配图")
    content = await c.feishu.download_uploaded_image(image_key)
    if content is None:
        raise HTTPException(502, "飞书没有返回这张配图，可能已被删除或无法读取")
    return Response(content, media_type=image_type(content), headers={"Cache-Control": "no-store"})


@router.post("/text")
async def send_text(req: Request, body: TextRequest):
    c = req.app.state.container
    conversation_id, chat_id = await target(req, body.conversation_id)
    if not body.text.strip():
        raise HTTPException(422, "请输入要发送的文字")
    async with c.runtime.chat_lock(conversation_id):
        await c.services.delivery.send(conversation_id, chat_id, body.text.strip(), source="manual")
    return {"ok": True, "message": "文字已发送"}


@router.post("/image")
async def send_image(
    req: Request,
    conversation_id: Annotated[int, Form(gt=0)],
    file: Annotated[UploadFile, File()],
):
    c = req.app.state.container
    conversation_id, chat_id = await target(req, conversation_id)
    if file.content_type not in {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/bmp",
    }:
        raise HTTPException(422, "请选择 PNG、JPEG、GIF、WebP 或 BMP 图片")
    content = await file.read(10 * 1024 * 1024 + 1)
    if not content or len(content) > 10 * 1024 * 1024:
        raise HTTPException(422, "图片不能为空且不能超过 10 MB")
    if image_type(content) != file.content_type:
        raise HTTPException(422, "图片格式无法识别或与声明不符")
    async with c.runtime.chat_lock(conversation_id):
        await c.services.delivery.send_image(conversation_id, chat_id, content)
    return {"ok": True, "message": "图片已发送"}


@router.post("/speak")
async def speak(req: Request, body: SpeakRequest):
    c = req.app.state.container
    conversation_id, chat_id = await target(req, body.conversation_id)
    try:
        reply, _ = await c.services.autonomous.proactive_speak(
            conversation_id,
            chat_id,
            body.trigger.strip() or c.config.gm_default_speak_trigger,
        )
    except DeliveryRejected as exc:
        raise HTTPException(409, "当前群或素材已变化，或飞书已拒绝本次发言，请核对后重试") from exc
    return {"ok": True, "message": "主动发言已发送", "reply": reply}


async def scheduled(req: Request, body: ScheduledRequest, kind: str):
    c = req.app.state.container
    conversation_id, chat_id = await target(req, body.conversation_id)
    event = next((e for e in c.config.scheduled_events if e["kind"] == kind), None)
    if event is None:
        raise HTTPException(404, "没有配置这项定时内容")
    date, _ = c.state_domain.local_date_hour(time.time())
    try:
        reply, _ = await c.services.scheduled.speak(
            conversation_id, chat_id, event, date, mark_date=body.mark
        )
    except DiaryNotReady as exc:
        raise HTTPException(409, str(exc)) from exc
    return {
        "ok": True,
        "message": event["name"] + "已发送",
        "reply": reply,
        "marked_date": date if body.mark else None,
    }


@router.post("/dream")
async def dream(req: Request, body: ScheduledRequest):
    return await scheduled(req, body, "dream")


@router.post("/diary")
async def diary(req: Request, body: ScheduledRequest):
    return await scheduled(req, body, "diary")


@router.post("/tick")
async def tick(req: Request, body: Target):
    conversation_id, chat_id = await target(req, body.conversation_id)
    spoke = await req.app.state.container.services.autonomous.tick_conversation(
        conversation_id, chat_id
    )
    return {
        "ok": True,
        "spoke": spoke,
        "message": "已产生一条发言" if spoke else "检查完成，当前无需发言",
    }


@router.post("/tick-all")
async def tick_all(req: Request):
    await req.app.state.container.services.autonomous.tick_all_conversations()
    return {"ok": True, "message": "已安排所有会话后台检查"}


@router.get("/conversations/{conversation_id}/deliveries")
async def deliveries(req: Request, conversation_id: int, limit: int = Query(100, ge=1, le=500)):
    """Read-only receipts. Uncertain delivery never authorizes automatic resending."""
    cid, _ = await target(req, conversation_id, local=True)
    return {"deliveries": await req.app.state.container.message_repo.delivery_review(cid, limit)}


@router.get("/conversations/{conversation_id}/voice-usage")
async def voice_usage(req: Request, conversation_id: int, days: int = Query(7, ge=1, le=90)):
    cid, _ = await target(req, conversation_id, local=True)
    return {"usage": await req.app.state.container.services.delivery.voice_usage(cid, days)}


@router.get("/conversations/{conversation_id}/campaign-metrics")
async def campaign_metrics(req: Request, conversation_id: int):
    cid, _ = await target(req, conversation_id, local=True)
    return {"campaigns": await req.app.state.container.services.campaigns.metrics(cid)}


@router.get("/conversations/{conversation_id}/interaction-metrics")
async def interaction_metrics(req: Request, conversation_id: int):
    cid, _ = await target(req, conversation_id, local=True)
    container = req.app.state.container
    counts = await container.message_repo.engagement(cid)
    stats = container.runtime.interjections.get(cid)
    return {
        "last_seven_days": counts,
        "since_startup": {
            "interjections": stats.sent if stats else 0,
            "answered": stats.answered if stats else 0,
        },
    }
