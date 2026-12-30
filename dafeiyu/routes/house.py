"""Group-member endpoints. No group or actor identifiers are accepted in member payloads."""

import asyncio
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from dafeiyu.domain.image import image_type
from dafeiyu.routes.gm import require_gm, target
from dafeiyu.services.house_service import Member

router = APIRouter()
SESSION = "__Secure-house"
OAUTH = "__Secure-house-login"
CALLBACK = "/house/oauth/callback"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Entry(Strict):
    entry: Literal["link", "tab", "menu"]


class Preferences(Strict):
    version: int = Field(ge=0)
    no_credit: bool
    no_public: bool
    no_followup: bool


class Correction(Strict):
    kind: Literal["fact", "alias"]
    id: int = Field(gt=0)
    version: int = Field(ge=0)
    action: Literal["correct", "stop", "ended"]
    text: str = Field(default="", max_length=300)


class Submission(Strict):
    action: Literal["submit", "withdraw"]
    value: str = Field(default="", max_length=40)


def service(req):
    c = req.app.state.container
    if not c.config.house_url:
        raise HTTPException(404, "小屋尚未开放")
    return c.services.house


@contextmanager
def access():
    try:
        yield
    except (PermissionError, httpx.HTTPError, RuntimeError, TimeoutError) as exc:
        raise HTTPException(403, "无法确认本群成员身份，请从群里的入口重新登录") from exc


@router.post("/gm/conversations/{cid}/house", dependencies=[Depends(require_gm)])
async def entry(req: Request, cid: int, body: Entry):
    _, chat = await target(req, cid)
    try:
        return await service(req).entry(cid, chat, body.entry)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, "请核对小屋配置、群归属与飞书权限") from exc


@router.get("/house/{slug}", include_in_schema=False)
async def home(req: Request, slug: str):
    service(req)
    return FileResponse(
        Path(__file__).resolve().parent.parent / "web" / "house.html",
        headers={
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/house/{slug}/login", include_in_schema=False)
async def login(
    req: Request, slug: str, page: Literal["", "diary", "dream", "works", "me", "events"] = ""
):
    with access():
        url, proof = await service(req).start(slug, page)
    redirect = RedirectResponse(url, status_code=303)
    redirect.set_cookie(OAUTH, proof, max_age=300, path=CALLBACK, secure=True, httponly=True)
    return redirect


@router.get(CALLBACK, include_in_schema=False)
async def callback(req: Request):
    # Do not include OAuth codes or state in the ASGI access log.
    query = req.query_params
    req.scope["query_string"] = b""
    with access():
        slug, sid, ttl, page = await service(req).finish(
            query.get("state", ""), req.cookies.get(OAUTH, ""), query.get("code", "")
        )
    path = f"/house/{slug}"
    redirect = RedirectResponse(f"{path}#{page}" if page else path, status_code=303)
    redirect.delete_cookie(OAUTH, path=CALLBACK, secure=True, httponly=True)
    redirect.set_cookie(SESSION, sid, max_age=ttl, path=path, secure=True, httponly=True)
    return redirect


def check_origin(req):
    if req.method != "GET" and req.headers.get("origin") != service(req).config.house_url:
        raise HTTPException(403, "请从小屋页面操作")


async def authenticate(req: Request, slug: str) -> Member:
    check_origin(req)
    if req.query_params:
        raise HTTPException(400, "此接口不接受查询参数")
    sid = req.cookies.get(SESSION)
    if not sid:
        raise HTTPException(401, "请先登录")
    with access():
        return await service(req).authenticate(slug, sid)


Current = Annotated[Member, Depends(authenticate)]


@router.post("/house/{slug}/logout")
async def logout(req: Request, slug: str):
    check_origin(req)
    service(req).logout(req.cookies.get(SESSION))
    response = Response(status_code=204)
    response.delete_cookie(SESSION, path=f"/house/{slug}", secure=True, httponly=True)
    return response


@router.get("/house/{slug}/book")
async def book(req: Request, member: Current):
    with access():
        return await service(req).book(member)


@router.get("/house/{slug}/me")
async def me(req: Request, member: Current):
    with access():
        info = await asyncio.to_thread(service(req).repo.personal, *member.identity)
        return dict(info, group=member.group_name, name=member.name)


@router.post("/house/{slug}/me")
async def update(req: Request, member: Current, body: Preferences | Correction):
    with access():
        try:
            return {"message": await service(req).update(member, body.model_dump())}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc


@router.post("/house/{slug}/campaigns/{campaign_id}")
async def campaign(req: Request, member: Current, campaign_id: str, body: Submission):
    try:
        message = await service(req).campaigns.member_action(
            member.cid, member.user, campaign_id, body.action, body.value
        )
        return {"message": message}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/house/{slug}/media/{mid}/{kind}")
async def media(req: Request, member: Current, mid: int, kind: Literal["image", "audio"]):
    with access():
        data = await service(req).media(member, mid, kind)
    mime = image_type(data or b"") if kind == "image" else "audio/ogg"
    if (
        not data
        or mime == "application/octet-stream"
        or (kind == "audio" and not data.startswith(b"OggS"))
    ):
        raise HTTPException(404, "图片或朗读暂不可用")
    return Response(data, media_type=mime, headers={"X-Content-Type-Options": "nosniff"})
