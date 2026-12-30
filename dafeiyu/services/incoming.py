from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from dataclasses import dataclass

from dafeiyu.domain.conversation import ConversationContext
from dafeiyu.domain.feishu_content import (
    DECLINE_MEDIA,
    message_body,
    post_parts,
    shared_summary,
    string,
)
from dafeiyu.domain.image import image_type
from dafeiyu.integrations.feishu_client import FeishuClient
from dafeiyu.integrations.llm_client import LLMClient
from dafeiyu.integrations.voice import MAX_BYTES, SAMPLE_BYTES_PER_SEC, decode_pcm, requests_voice
from dafeiyu.repositories.conversation_repo import (
    AdmissionPending,
    ConversationRepository,
    active_group,
)
from dafeiyu.repositories.feishu_records import inbox_key
from dafeiyu.repositories.message_repo import MessageRepository
from dafeiyu.repositories.sqlite import run_io
from dafeiyu.repositories.sticker_repo import TEACHING, WITHDRAW, StickerRepository
from dafeiyu.repositories.system_repo import SystemRepository
from dafeiyu.repositories.visibility import put, recalled, value
from dafeiyu.repositories.voice_usage import measure_voice
from dafeiyu.runtime import RuntimeState, metrics

log = logging.getLogger("dafeiyu")
MEDIA = {"audio", "file", "media", "sticker"}
REQUEST_MEDIA = re.compile("语音|转写|转文字|听听|听一下|附件|文件|视频|读一下|看看|分析|总结")
MEMBER_NAMES_TTL_SEC = 1800
MEMBER_NAMES_REFRESH_AHEAD_SEC = 300
MEMBER_NAMES_TIMEOUT_SEC = 5
MEMBER_NAMES_WAIT_SEC = 0.5
MEMBER_NAMES_RETRY_SEC = 30


@dataclass(frozen=True)
class IncomingMessage:
    message_id: str
    chat_id: str
    sender_open_id: str
    sender_name: str
    text: str
    direct: bool
    fallback: str = ""
    sent_at: float = 0.0
    mentions: tuple[dict, ...] = ()
    content_kind: str = "text"
    evidence_text: str | None = None
    parent_id: str = ""
    conversation_id: int = 0
    root_id: str = ""
    thread_id: str = ""
    file_key: str = ""
    voice_requested: bool = False
    accepted_revision: int = 0
    media_source_id: str = ""
    persisted_text: str | None = None


class IncomingService:
    """Translate Feishu message envelopes into chat content; addressing stays metadata."""

    def __init__(
        self,
        context: ConversationContext,
        system: SystemRepository,
        feishu: FeishuClient,
        llm: LLMClient,
        conversations: ConversationRepository,
        runtime: RuntimeState,
    ):
        self.context, self.system, self.feishu, self.llm = context, system, feishu, llm
        self.conversations = conversations
        self.messages = MessageRepository(conversations.db)
        self.stickers = StickerRepository(conversations.db)
        self.runtime = runtime
        self.name_refreshes: dict[str, asyncio.Task] = {}

    async def _refresh_names(self, chat: str) -> None:
        started = time.monotonic()
        try:
            await self.system.set_sys_cache(f"member_refresh:{chat}", "1", MEMBER_NAMES_RETRY_SEC)
            async with asyncio.timeout(MEMBER_NAMES_TIMEOUT_SEC):
                names = await self.feishu.chat_member_names(chat)
            stored = bool(names) and await self.system.store_member_names(
                chat, json.dumps(names, ensure_ascii=False), MEMBER_NAMES_TTL_SEC
            )
            metrics.info(
                "member lookup count=%d stored=%s ms=%.1f",
                len(names),
                stored,
                (time.monotonic() - started) * 1000,
            )
        except Exception as exc:
            log.warning(
                "chat member names unavailable: %s ms=%.1f",
                type(exc).__name__,
                (time.monotonic() - started) * 1000,
            )
        finally:
            self.name_refreshes.pop(chat, None)

    async def display_name(self, chat_id: str, open_id: str) -> str:
        """Wait briefly on cold start. Slow lookups continue for subsequent messages."""
        if not open_id:
            return ""
        cached, refresh = await self.system.member_names(chat_id, MEMBER_NAMES_REFRESH_AHEAD_SEC)
        task = self.name_refreshes.get(chat_id)
        if refresh and task is None:
            task = self.runtime.spawn(self._refresh_names(chat_id))
            self.name_refreshes[chat_id] = task
        metrics.info("member names cache_hit=%s refreshing=%s", bool(cached), task is not None)
        if not cached and task:
            done, _ = await asyncio.wait({task}, timeout=MEMBER_NAMES_WAIT_SEC)
            if done:
                cached = await self.system.get_sys_cache(f"chat_member_names:{chat_id}")
        return json.loads(cached).get(open_id, "") if cached else ""

    async def _usable(self, cid: int, *ids: str, durable=False) -> bool:
        if not await self.conversations.is_active_group(cid):
            if durable:
                raise AdmissionPending
            return False
        for mid in ids:
            if mid and await self.messages.is_recalled(cid, mid):
                return False
        return True

    async def caption(self, message_id: str, key: str, cid: int, *, request_id: str = "") -> str:
        try:
            if not await self._usable(cid, message_id, request_id):
                return ""
            image = await self.feishu.download_image(message_id, key) if key else None
            mime = image_type(image) if image else None
            caption = (
                await self.llm.caption_image(image, mime_type=mime)
                if mime
                and mime.startswith("image/")
                and await self._usable(cid, message_id, request_id)
                else None
            )
        except Exception as exc:
            log.warning("image caption unavailable: %s", type(exc).__name__)
            caption = None
        return f"【发了一张图：{caption}】" if caption else "【发了一张图，但没看清】"

    async def _attachment(self, cid, mid, ref, request_id):
        """Read a requested resource only. It is never eligible as personal evidence."""
        if ref.get("declined") or not await self._usable(cid, mid, request_id):
            return ""
        kind, key = ref["kind"], ref.get("file_key")
        try:
            async with asyncio.timeout(12):
                if kind == "media" and ref.get("image_key"):
                    frame = await self.caption(mid, ref["image_key"], cid, request_id=request_id)
                    return "【只读取视频封面】" + frame
                if (
                    kind == "file"
                    and key
                    and re.search(
                        r"\.(?:txt|md|log|csv|json|py|js|ts|yaml|toml|sql)$", ref["file_name"], re.I
                    )
                ):
                    body = await self.feishu.download_file(mid, key, 128 * 1024)
                    if body and b"\x00" not in body:
                        excerpt = body.decode("utf-8-sig").strip()[:2500]
                        if excerpt:
                            return f"【附件节选，仅供本轮参考，非本人原话】\n{excerpt}"
                if kind == "audio" and key and self.context.config.feishu_asr_enabled:
                    if int(ref.get("duration") or 0) >= 60000:
                        return ""
                    audio = await self.feishu.download_file(mid, key, MAX_BYTES)
                    if not audio:
                        return ""
                    pcm = await decode_pcm(audio, 60)
                    if await self._usable(cid, mid, request_id):
                        async with measure_voice(
                            self.conversations.db,
                            self.context.config,
                            cid,
                            "asr",
                            duration_ms=round(len(pcm) * 1000 / SAMPLE_BYTES_PER_SEC),
                        ) as usage:
                            transcript = await self.feishu.recognize_audio(pcm)
                            usage["success"] = bool(transcript)
                        if transcript:
                            return (
                                "【语音自动转写，可能听错，关键内容需要本人确认】"
                                + transcript[:2000]
                            )
        except Exception as exc:
            log.warning("attachment unavailable kind=%s error=%s", kind, type(exc).__name__)
        return ""

    @staticmethod
    def _reference(kind: str, data: dict) -> dict:
        # The platform may include a caption alongside the original attachment.
        # Respect a refusal on that resource; never infer a member-wide setting.
        caption = string(data.get("text")) or string(data.get("caption"))
        return dict(
            kind=kind,
            file_key=string(data.get("file_key")),
            image_key=string(data.get("image_key")),
            file_name=string(data.get("file_name"))[:180],
            duration=data.get("duration"),
            declined=bool(DECLINE_MEDIA.search(caption)),
        )

    async def _quoted_media(self, cid, chat, parent, text, direct) -> dict | None:
        if not parent or not await self._usable(cid, parent):
            return None
        cached = await self.system.get_sys_cache(f"media:{cid}:{parent}")
        if cached:
            return json.loads(cached)
        if not direct or not (TEACHING.fullmatch(text) or REQUEST_MEDIA.search(text)):
            return None
        if await self.messages.find_by_source_message_id(cid, parent):
            return None
        try:
            async with asyncio.timeout(2):
                item = await self.feishu.get_message(chat, parent)
            if (
                item
                and item.get("chat_id") == chat
                and item.get("message_id") == parent
                and (item.get("sender") or {}).get("sender_type") == "user"
                and item.get("msg_type") in MEDIA
                and not item.get("deleted")
                and await self._usable(cid, parent)
            ):
                ref = self._reference(item["msg_type"], message_body(item["body"]))
                await self._cache_media(cid, chat, parent, ref)
                return ref
        except Exception as exc:
            log.warning("quoted media unavailable: %s", type(exc).__name__)
        return None

    async def _cache_media(self, cid, chat, mid, ref):
        # Quoted resources fetched on demand can be recalled without chat_id.
        # Associate them with exactly one group, without adding a chat message.
        def write():
            with self.conversations.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if not active_group(conn, cid, chat) or recalled(conn, chat, mid):
                    return
                owner = f"owner:{mid}"
                put(conn, owner, cid if int(value(conn, owner, cid)) == cid else 0)
                conn.execute(
                    "INSERT OR REPLACE INTO sys_cache(key,val,expires_at) VALUES(?,?,?)",
                    (f"media:{cid}:{mid}", json.dumps(ref), time.time() + 7 * 86400),
                )

        await run_io(write)

    async def _adjacent_cue(self, cid, sender, sent_at, thread):
        # Only the immediately preceding comment by this same speaker, in the same
        # thread. A nearby remark by someone else is not a sticker explanation.
        rows = self.conversations.runtime.observer_buffer.get(cid)
        if not rows:
            rows = await self.messages.recent_messages(cid, 1)
        if rows:
            last = rows[-1]
            if (
                last.get("role", "user") == "user"
                and (last.get("sender_open_id") or last.get("open_id")) == sender
                and last.get("thread_id", "") == thread
                and last.get("source_message_id")
                and 0 <= sent_at - last["ts"] <= 15
            ):
                return last
        return None

    async def parse(self, event: dict) -> IncomingMessage | None:
        message = event.get("message") or {}
        if not isinstance(message, dict) or message.get("chat_type") != "group":
            return None
        message_id, chat_id = message.get("message_id"), message.get("chat_id")
        if not all(isinstance(value, str) and value.strip() for value in (message_id, chat_id)):
            return None
        sender = event.get("sender")
        if not isinstance(sender, dict) or sender.get("sender_type") != "user":
            return None
        account = sender.get("sender_id")
        if not isinstance(account, dict) or not (
            sender_id := string(account.get("open_id")).strip()
        ):
            return None
        kind = string(message.get("message_type"))
        data = message_body(message)
        if (not data and kind != "merge_forward") or (
            kind == "text" and not isinstance(data.get("text"), str)
        ):
            return None
        pending_key = inbox_key(chat_id, message_id) if "accepted_revision" in event else ""
        cid, allowed = await self.conversations.confirm_group_event(
            chat_id, pending_key=pending_key
        )
        if not allowed:
            return None
        mentions = [
            m
            for m in (message.get("mentions") or [])
            if isinstance(m, dict)
            and isinstance(m.get("id"), dict)
            and string(m["id"].get("open_id"))
            and isinstance(m.get("key", ""), str)
            and isinstance(m.get("name", ""), str)
        ]
        bot_id = ""
        if mentions:
            try:
                bot_id = await self.feishu.get_bot_open_id()
            except Exception as exc:
                if pending_key:
                    # Without the bot ID an @ cannot safely become an observer message.
                    raise
                log.warning("bot identity unavailable: %s", type(exc).__name__)
        direct = bool(bot_id) and any(m["id"]["open_id"] == bot_id for m in mentions)
        if cid is None:
            if not direct:
                return None
            cid = await self.conversations.get_or_create_conversation(
                chat_id, pending_key=pending_key
            )
            if cid is None:
                return None
        if not await self._usable(cid, message_id, durable=bool(pending_key)):
            return None
        try:
            sent_at = float(message.get("create_time", "")) / 1000
            if not math.isfinite(sent_at) or sent_at <= 0:
                raise ValueError("invalid event time")
        except (ValueError, TypeError):
            sent_at = time.time()
        people = {
            m["id"]["open_id"]: m.get("name") or ""
            for m in mentions
            if m["id"]["open_id"] != bot_id
        }
        parent_id = string(message.get("parent_id")).strip()
        file_key = string(data.get("file_key"))
        fallback, text, evidence_text = "", "", ""
        media_source_id = ""
        persisted_text = None
        if kind == "image":
            if not DECLINE_MEDIA.search(string(data.get("text")) + string(data.get("caption"))):
                text = await self.caption(message_id, data.get("image_key") or "", cid)
        elif kind == "post":
            # A refusal may follow the image, even in a later paragraph.
            segments = list(post_parts(data, mentions, bot_id, people))
            evidence_text = "".join(human for human, key in segments if not key).strip()
            parts = []
            remaining = 0 if DECLINE_MEDIA.search(evidence_text) else 4
            for human, key in segments:
                if key:
                    parts.append(
                        await self.caption(message_id, key, cid) if remaining else "【图片未读取】"
                    )
                    remaining = max(0, remaining - 1)
                else:
                    parts.append(human)
            text = "".join(parts).strip()
        elif kind == "text":
            text = self.context.clean_text(data["text"], mentions, bot_id)
            evidence_text = text
        elif kind in MEDIA:
            ref = self._reference(kind, data)
            # Keep a short-lived pointer only. Unaddressed audio/files never start a download.
            await self._cache_media(cid, chat_id, message_id, ref)
            parent = None
            if parent_id and kind in {"audio", "sticker"}:
                parent = await self.messages.find_by_source_message_id(cid, parent_id)
            if kind == "sticker":
                if not parent_id:
                    parent = await self._adjacent_cue(
                        cid, sender_id, sent_at, string(message.get("thread_id"))
                    )
                if parent and parent.get("role", "user") == "user" and parent.get("evidence_text"):
                    await self.stickers.learn(
                        cid,
                        sender_id,
                        parent["source_message_id"],
                        message_id,
                        file_key,
                        parent["evidence_text"],
                        sent_at,
                        direct=False,
                    )
                fallback = "sticker"
            elif direct or (kind == "audio" and parent and parent["role"] == "assistant"):
                text = await self._attachment(cid, message_id, ref, parent_id)
                if not text:
                    fallback = "audio" if kind == "audio" else "non_text"
                else:
                    media_source_id = message_id
                    persisted_text = {"audio": "【语音】", "media": "【视频】", "file": "【文件】"}[
                        kind
                    ]
            else:
                fallback = "non_text"
        else:
            text = shared_summary(kind, data)
            if not text:
                fallback = "non_text"
        if kind in {"post", "text"}:
            for oid, name in people.items():
                if oid != sender_id and name and f"@{name}" not in text:
                    text = (text + " @" + name).strip()
            ref = None
            if not DECLINE_MEDIA.search(evidence_text):
                ref = await self._quoted_media(cid, chat_id, parent_id, evidence_text, direct)
            withdrawal = direct and WITHDRAW.fullmatch(evidence_text)
            if withdrawal and parent_id and not ref:
                taught = await self.system.get_sys_cache(f"sticker_source:{cid}:{parent_id}")
                if taught:
                    ref = {"kind": "sticker", **json.loads(taught)}
            if ref and ref["kind"] == "sticker":
                await self.stickers.learn(
                    cid,
                    sender_id,
                    message_id,
                    ref.get("mid", parent_id),
                    ref["file_key"],
                    evidence_text,
                    sent_at,
                    direct=direct,
                )
                text += "\n【引用本群贴纸，仅知道用法，看不到画面】"
            elif (
                direct
                and not ref
                and (withdrawal or (not parent_id and TEACHING.fullmatch(evidence_text)))
            ):
                fallback = "sticker_reference"
            elif direct and ref and (ref["kind"] == "audio" or REQUEST_MEDIA.search(text)):
                excerpt = await self._attachment(cid, parent_id, ref, message_id)
                if excerpt:
                    media_source_id = parent_id
                    persisted_text = text
                    text = (text + "\n" + excerpt).strip()
                else:
                    fallback = "audio" if ref["kind"] == "audio" else "non_text"
        if not text and not fallback:
            fallback = "empty_text"
        sender_name = await self.display_name(chat_id, sender_id) if text else ""
        if not await self._usable(cid, message_id, media_source_id, durable=bool(pending_key)):
            return None
        return IncomingMessage(
            message_id=message_id,
            chat_id=chat_id,
            sender_open_id=sender_id,
            sender_name=sender_name,
            text=text,
            direct=direct,
            fallback=fallback,
            sent_at=sent_at,
            mentions=tuple({"open_id": oid, "name": name} for oid, name in people.items()),
            content_kind=kind or "unknown",
            evidence_text=evidence_text,
            parent_id=parent_id,
            conversation_id=cid,
            root_id=string(message.get("root_id")).strip(),
            thread_id=string(message.get("thread_id")).strip(),
            file_key=file_key,
            voice_requested=bool(direct and requests_voice(evidence_text)),
            media_source_id=media_source_id,
            persisted_text=persisted_text,
        )
