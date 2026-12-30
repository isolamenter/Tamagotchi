from __future__ import annotations

import hmac
import json
import logging

from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import JSONResponse

log = logging.getLogger("dafeiyu")
router = APIRouter()
MAX_WEBHOOK_BYTES = 10 * 1024 * 1024


@router.post("/feishu/webhook")
async def feishu_webhook(req: Request, background: BackgroundTasks):
    container = req.app.state.container
    try:
        payload = bytearray()
        async for chunk in req.stream():
            if len(payload) + len(chunk) > MAX_WEBHOOK_BYTES:
                return JSONResponse({"code": 413}, status_code=413)
            payload.extend(chunk)
        raw = json.loads(payload)
    except Exception:
        log.warning("malformed webhook body (not JSON)")
        return JSONResponse({"code": 400}, status_code=400)
    if not isinstance(raw, dict):
        log.warning("webhook body is not a JSON object: %r", type(raw).__name__)
        return JSONResponse({"code": 400}, status_code=400)

    if "encrypt" in raw:
        if not container.config.feishu_encrypt_key:
            log.error("received encrypted payload but FEISHU_ENCRYPT_KEY not set")
            return JSONResponse({"code": 400}, status_code=400)
        try:
            body = json.loads(container.feishu.decrypt(raw["encrypt"]))
        except Exception:
            log.warning("decrypt failed")
            return JSONResponse({"code": 400}, status_code=400)
    else:
        body = raw

    if not isinstance(body, dict):
        return JSONResponse({"code": 400}, status_code=400)
    if body.get("type") == "url_verification":
        if not isinstance(body.get("token"), str) or not hmac.compare_digest(
            body["token"].encode(), container.config.feishu_verification_token.encode()
        ):
            return JSONResponse({"code": 401}, status_code=401)
        return {"challenge": body.get("challenge")}

    header = body.get("header") or {}
    if not isinstance(header, dict):
        return JSONResponse({"code": 400}, status_code=400)

    if not isinstance(header.get("token"), str) or not hmac.compare_digest(
        header["token"].encode(), container.config.feishu_verification_token.encode()
    ):
        log.warning("verification token mismatch")
        return JSONResponse({"code": 401}, status_code=401)

    config = container.config
    tenant = header.get("tenant_key")
    if (
        header.get("app_id") != config.feishu_app_id
        or not isinstance(tenant, str)
        or not tenant.strip()
        or len(tenant) > 256
        or (config.feishu_tenant_key and tenant != config.feishu_tenant_key)
    ):
        return JSONResponse({"code": 401}, status_code=401)
    event = body.get("event")
    if not isinstance(event, dict) or not all(
        isinstance(header.get(key), str) and 0 < len(header[key]) <= 256
        for key in ("event_id", "event_type")
    ):
        return JSONResponse({"code": 400}, status_code=400)
    services = container.services
    if header["event_type"] == "card.action.trigger":
        return await services.campaigns.callback(header, event)
    key = await services.events.accept(header, event)
    if key:
        background.add_task(services.events.process, key)
    return {"code": 0}
