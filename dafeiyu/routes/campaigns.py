"""GM initiates a single shared message and reviews anonymous naming proposals."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import Field

from dafeiyu.routes.gm import Target, require_gm, target

router = APIRouter(prefix="/gm/campaigns", dependencies=[Depends(require_gm)])


class Start(Target):
    request_id: str = Field(pattern="^[a-zA-Z0-9_-]{8,64}$")
    kind: Literal["naming", "vote"]
    title: str = Field(min_length=1, max_length=60)
    options: list[str] = Field(default_factory=list, max_length=8)
    deadline: float = Field(gt=0, allow_inf_nan=False)


class Finish(Target):
    entry_id: str = Field(pattern="^([a-f0-9]{24})?$")


@router.get("")
async def listing(req: Request, conversation_id: int = Query(gt=0)):
    cid, _ = await target(req, conversation_id)
    try:
        return {"campaigns": await req.app.state.container.services.campaigns.admin(cid)}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("")
async def start(req: Request, body: Start):
    cid, chat = await target(req, body.conversation_id)
    service = req.app.state.container.services.campaigns
    try:
        campaign = await service.start(cid, chat, **body.model_dump(exclude={"conversation_id"}))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"ok": campaign["delivery"] == "sent", "campaign": campaign}


@router.post("/{campaign_id}/finish")
async def finish(req: Request, campaign_id: str, body: Finish):
    cid, _ = await target(req, body.conversation_id)
    service = req.app.state.container.services.campaigns
    try:
        campaign = await service.finish(cid, campaign_id, body.entry_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"ok": True, "campaign": campaign}
