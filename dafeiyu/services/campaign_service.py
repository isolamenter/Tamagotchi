"""Synchronous card receipts and asynchronous, coalesced original-card refreshes."""

import asyncio
import logging
import sqlite3
import time

from dafeiyu.domain.campaign import card
from dafeiyu.integrations.feishu_client import DeliveryRejected, receipt_id
from dafeiyu.integrations.house_client import house_link
from dafeiyu.repositories.campaign_repo import ADMIN, UNAVAILABLE, CampaignRepository
from dafeiyu.runtime import metrics

log = logging.getLogger("dafeiyu")


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise ValueError(UNAVAILABLE)
    return value


class CampaignService:
    def __init__(self, config, conversations, feishu, runtime):
        self.config = config
        self.conversations = conversations
        self.feishu = feishu
        self.runtime = runtime
        self.repo = CampaignRepository(conversations.db, config)
        self.enabled = bool(config.feishu_campaigns_enabled and config.feishu_tenant_key)
        self._flush_lock = asyncio.Lock()

    def _require_enabled(self):
        if not self.enabled:
            raise ValueError("群内征集尚未开启")

    def _card(self, c):
        return card(c, self.config.proactive_tz_offset_hours, house_link(self.config, c["cid"]))

    async def start(self, cid, chat, **details):
        self._require_enabled()
        async with self.runtime.chat_lock(cid):
            c, fresh = await asyncio.to_thread(self.repo.reserve, cid, chat, **details)
            if fresh:
                try:
                    if not await self.conversations.is_active_group(cid, chat):
                        raise DeliveryRejected()
                    message = receipt_id(
                        await self.feishu.send_card(chat, self._card(c), uuid=c["id"])
                    )
                except DeliveryRejected:
                    c = await asyncio.to_thread(self.repo.receipt, c, "")
                except Exception as exc:
                    # Reservation remains uncertain. Repeating request_id will not send again.
                    log.warning(
                        "campaign send uncertain conversation=%d error=%s", cid, type(exc).__name__
                    )
                else:
                    c = await asyncio.to_thread(self.repo.receipt, c, message)
            return {k: c[k] for k in ADMIN}

    async def metrics(self, cid):
        return await asyncio.to_thread(self.repo.metrics, cid)

    async def admin(self, cid):
        return await asyncio.to_thread(self.repo.listing, cid)

    async def finish(self, cid, token, entry_id):
        self._require_enabled()
        c = await asyncio.to_thread(self.repo.finish, cid, token, entry_id)
        return {k: c[k] for k in ADMIN}

    async def for_member(self, cid, open_id):
        if not self.enabled:
            return []
        return await asyncio.to_thread(self.repo.listing, cid, _text(open_id))

    async def member_action(self, cid, open_id, campaign_id, action, value):
        self._require_enabled()
        if action not in ("submit", "withdraw"):
            raise ValueError(UNAVAILABLE)
        return await asyncio.to_thread(
            self.repo.action, cid, _text(open_id), campaign_id, action, value
        )

    async def callback(self, header, event):
        """The webhook has already authenticated the request. Do no network I/O here."""
        started = time.monotonic()
        result = await self._callback(header, event)
        metrics.info(
            "campaign callback outcome=%s ms=%.1f",
            result["toast"]["type"],
            1000 * (time.monotonic() - started),
        )
        return result

    async def _callback(self, header, event):
        try:
            self._require_enabled()
            operator, context, action = event["operator"], event["context"], event["action"]
            app, tenant = self.repo.scope
            if (
                header["event_type"] != "card.action.trigger"
                or header["app_id"] != app
                or header["tenant_key"] != tenant
                or operator["tenant_key"] != tenant
                or event["host"] != "im_message"
                or event.get("delivery_type") == "url_preview"
                or action["tag"] != "button"
            ):
                raise ValueError(UNAVAILABLE)
            button = action["value"]
            op = button["op"]
            value = action["form_value"]["entry"] if op == "submit" else button.get("choice")
            stamp = str(header["create_time"])
            if not stamp.isascii() or not stamp.isdecimal() or len(stamp) not in (13, 16):
                raise ValueError(UNAVAILABLE)
            callback = {
                "event": f"card:{app}:{tenant}:{_text(header['event_id'])}",
                "stamp": int(stamp.ljust(16, "0")),
                "message": _text(context["open_message_id"]),
                "chat": _text(context["open_chat_id"]),
            }
            reply = await asyncio.wait_for(
                asyncio.to_thread(
                    self.repo.action,
                    None,
                    _text(operator["open_id"]),
                    button["campaign"],
                    op,
                    value,
                    callback,
                ),
                timeout=2,
            )
        except (sqlite3.Error, TimeoutError):
            return {"toast": {"type": "warning", "content": "暂未确认，请查看本人的记录"}}
        except (KeyError, TypeError, AttributeError):
            return {"toast": {"type": "warning", "content": UNAVAILABLE}}
        except ValueError as exc:
            return {"toast": {"type": "warning", "content": str(exc)}}
        return {"toast": {"type": "info", "content": reply}}

    async def _refresh(self, cid, token):
        c = await asyncio.to_thread(self.repo.prepare, cid, token)
        if c is None:
            return
        try:
            await self.feishu.update_card_message(c["message_id"], self._card(c))
        except Exception as exc:
            log.warning("campaign refresh failed conversation=%d error=%s", cid, type(exc).__name__)
            await asyncio.to_thread(self.repo.displayed, c, False)
        else:
            await asyncio.to_thread(self.repo.displayed, c, True)

    async def flush(self):
        self._require_enabled()
        async with self._flush_lock:
            due = await asyncio.to_thread(self.repo.due)
            for i in range(0, len(due), 4):
                await asyncio.gather(*(self._refresh(*key) for key in due[i : i + 4]))

    async def run_loop(self):
        while self.enabled:
            try:
                await self.flush()
            except Exception as exc:
                log.warning("campaign sweep failed error=%s", type(exc).__name__)
            await asyncio.sleep(1)
