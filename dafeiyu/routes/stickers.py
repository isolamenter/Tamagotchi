from fastapi import APIRouter, Depends, HTTPException, Request

from dafeiyu.routes.gm import require_gm, target

router = APIRouter(prefix="/gm/conversations", dependencies=[Depends(require_gm)])


@router.get("/{conversation_id}/stickers")
async def stickers(req: Request, conversation_id: int):
    cid, _ = await target(req, conversation_id)
    repo = req.app.state.container.services.incoming.stickers
    return {"stickers": await repo.list(cid, include_disabled=True)}


@router.delete("/{conversation_id}/stickers/{sticker_id}")
async def disable(req: Request, conversation_id: int, sticker_id: str):
    cid, _ = await target(req, conversation_id)
    repo = req.app.state.container.services.incoming.stickers
    if not await repo.disable(cid, sticker_id):
        raise HTTPException(404, "找不到本群的贴纸")
    req.app.state.container.runtime.advance_dialogue(cid)
    return {"ok": True}
