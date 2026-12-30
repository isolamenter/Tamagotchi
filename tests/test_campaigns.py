"""A campaign is one message. Clicks, votes and inspections are never dialogue."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from dafeiyu.app import create_app
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.campaign_repo import (
    close_group,
    feedback,
    recall_card,
    revoke_contributions,
)
from dafeiyu.repositories.feishu_records import reaction
from dafeiyu.repositories.reflection_repo import write
from dafeiyu.services.campaign_service import CampaignService
from tests.helpers import FakeLLM, container, make_config

NOW = 1_800_000_000
TENANT = "tenant-fixture"
CHAT = "chat-fixture"
NAME = "橘子汽水早晨"


def click(
    token,
    idx=1,
    *,
    user="alice",
    op="submit",
    entry=NAME,
    chat=CHAT,
    message="om_card",
    tenant=TENANT,
    choice=0,
    host="im_message",
    at=NOW,
):
    return {
        "header": dict(
            event_id=f"event-{idx}",
            create_time=str(int(at * 1_000_000) + idx),
            event_type="card.action.trigger",
            token="verify-fixture",
            tenant_key=TENANT,
            app_id="fixture",
        ),
        "event": dict(
            operator=dict(tenant_key=tenant, open_id=user),
            host=host,
            token="never-persist",
            action=dict(
                tag="button",
                value=dict(campaign=token, op=op, choice=choice),
                form_value={"entry": entry},
            ),
            context=dict(open_chat_id=chat, open_message_id=message),
        ),
    }


def config(path):
    return make_config(path, FEISHU_TENANT_KEY=TENANT, FEISHU_CAMPAIGNS_ENABLED="true")


class CampaignTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / "campaign.db"
        self.c = container(db)
        self.addAsyncCleanup(self.c.runtime.close)
        self.config = config(db)
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)
        self.bot = self.c.feishu
        self.bot.send_card = AsyncMock(return_value="om_card")
        self.bot.update_card_message = AsyncMock()
        self.service = self.restart()
        self.start = dict(
            request_id="request-1",
            kind="naming",
            title="晚起霞光铺 · 第一罐朝霞",
            options=[],
            deadline=NOW + 600,
        )
        self.clock = self.enterContext(patch("dafeiyu.repositories.campaign_repo.time")).time
        self.clock.return_value = NOW

    def restart(self):
        return CampaignService(self.config, self.c.conversation_repo, self.bot, self.c.runtime)

    async def begin(self, **changes):
        item = await self.service.start(self.cid, CHAT, **(self.start | changes))
        self.token = item["id"]
        return item

    async def act(self, idx=1, **kwargs):
        result = await self.service.callback(**click(self.token, idx, **kwargs))
        return result["toast"]

    async def test_concurrent_submissions_and_restart_do_not_expose_private_text(self):
        item = await self.begin()
        self.assertEqual(item["delivery"], "sent")
        self.assertEqual(item, await self.begin())
        self.bot.send_card.assert_awaited_once()
        _, card = self.bot.send_card.await_args.args
        self.assertEqual(card["config"], {"update_multi": True, "enable_forward": False})
        self.assertEqual(card["schema"], "2.0")
        self.assertEqual(self.bot.send_card.await_args.kwargs["uuid"], self.token)
        await asyncio.gather(self.act(), self.act(2, user="bob", entry="未采用"))
        await self.act(3, entry="汽水")
        await self.act(3, entry="伪造重放")
        await self.act(1, entry="迟到操作")
        self.service = self.restart()
        (mine,) = await self.service.for_member(self.cid, "alice")
        self.assertEqual((mine["mine"], mine["participants"]), ("汽水", 2))
        self.assertNotIn("未采用", str(mine))
        self.assertEqual((await self.act(5, op="show", user="bob"))["content"], "未采用")
        self.assertEqual((await self.act(6, op="show", user="other"))["content"], "还没有提交")
        self.assertEqual((await self.service.admin(self.cid))[0]["entries"], [])
        await self.service.flush()
        self.bot.update_card_message.assert_awaited_once()
        mid, patch_card = self.bot.update_card_message.await_args.args
        self.assertEqual(mid, "om_card")
        self.assertIn("2 人", str(patch_card))
        for secret in ("汽水", "未采用", "alice", "bob", "om_card", CHAT):
            self.assertNotIn(secret, str(patch_card))
        with self.c.db.connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)
            self.assertFalse(
                conn.execute("SELECT 1 FROM sys_cache WHERE val LIKE '%never-persist%'").fetchone()
            )
        self.assertFalse(self.c.llm.calls)

    async def test_deadline_moderation_and_withdrawal(self):
        await self.begin()
        await self.act()
        await self.act(2, user="bob", entry="晚安")
        with self.assertRaises(ValueError):
            await self.service.finish(self.cid, self.token, "")
        self.clock.return_value = NOW + 600
        self.assertEqual((await self.act(3, entry="截止后提交"))["type"], "warning")
        (review,) = await self.service.admin(self.cid)
        entries = {e["value"]: e["id"] for e in review["entries"]}
        self.assertEqual(review["status"], "review")
        self.assertEqual((await self.act(4, op="withdraw"))["type"], "warning")
        await self.service.member_action(self.cid, "bob", self.token, "withdraw", "")
        with self.assertRaises(ValueError):
            await self.service.finish(self.cid, self.token, entries["晚安"])
        attempts = await asyncio.gather(
            *(self.service.finish(self.cid, self.token, entries[NAME]) for _ in range(2)),
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(x, ValueError) for x in attempts), 1)
        await self.restart().flush()
        self.assertIn(NAME, str(self.bot.update_card_message.await_args))
        with self.c.db.connect() as conn:
            reaction(conn, TENANT, dict(mid="om_card", uid="alice", emoji="SMILE", at=5), True)
            (data,) = feedback(conn, self.cid, NOW, NOW + 600)
            self.assertEqual(data["result"], NAME)
            self.assertEqual(data["card_reactions"], {"people": 1, "reactions": {"SMILE": 1}})
            self.assertNotIn("alice", str(data))
            self.assertFalse(feedback(conn, self.cid, NOW, NOW + 599))
            write(conn, f"member:{self.cid}:alice", {"no_public": True})
            self.assertFalse(feedback(conn, self.cid, NOW, NOW + 600))
            write(conn, f"member:{self.cid}:alice", {"no_public": False})
            write(conn, f"life_job:{self.cid}", {"frozen": NOW})
        for ts, text in [(NOW, "此前的日记"), (NOW + 610, NAME)]:
            await self.c.message_repo.append_message(
                self.cid, "assistant", text, source="diary", ts=ts
            )
        await self.service.member_action(self.cid, "alice", self.token, "withdraw", "")
        self.assertFalse(await self.c.system_repo.get_sys_cache(f"life_job:{self.cid}"))
        visible = await self.c.message_repo.recent_messages(self.cid, 10)
        self.assertEqual([m["content"] for m in visible], ["此前的日记"])
        await self.service.flush()
        self.assertNotIn(NAME, str(self.bot.update_card_message.await_args))
        self.assertNotIn(NAME, str(await self.service.for_member(self.cid, "bob")))
        self.bot.send_card.assert_awaited_once()

    async def test_submission_during_patch_survives_old_ack_and_next_restart(self):
        await self.begin()
        await self.act()
        started, finish = asyncio.Event(), asyncio.Event()

        async def patch_in_progress(*args):
            started.set()
            await finish.wait()

        self.bot.update_card_message.side_effect = patch_in_progress
        patch_task = asyncio.create_task(self.service.flush())
        await asyncio.wait_for(started.wait(), 2)
        try:
            self.assertEqual((await self.act(2, user="bob"))["type"], "info")
        finally:
            finish.set()
            await patch_task
        self.bot.update_card_message.side_effect = None
        await self.restart().flush()
        self.assertEqual(self.bot.update_card_message.await_count, 2)
        self.assertIn("2 人", str(self.bot.update_card_message.await_args))
        self.assertNotIn(NAME, str(self.bot.update_card_message.await_args))

    async def test_oral_withdrawal_cannot_erase_newer_or_another_members_entry(self):
        await self.begin()
        self.clock.return_value = NOW + 15
        await self.act(user="alice")
        await self.act(2, user="bob", entry="朝霞")
        with self.c.db.connect() as conn:
            revoke_contributions(conn, self.cid, "alice", NOW + 10)
        (alice,) = await self.service.for_member(self.cid, "alice")
        self.assertEqual((alice["mine"], alice["participants"]), ("", 1))
        await self.act(3, user="alice", at=NOW + 11, entry="新名字")
        with self.c.db.connect() as conn:
            revoke_contributions(conn, self.cid, "alice", NOW + 10)
        (alice,) = await self.service.for_member(self.cid, "alice")
        self.assertEqual((alice["mine"], alice["participants"]), ("新名字", 2))

    async def test_vote_ordering_and_only_display_retried(self):
        await self.begin(kind="vote", options=["桃子", "柠檬"])
        await self.act(3, op="vote", choice=0)
        await self.act(5, op="vote", choice=1)
        await self.act(4, op="vote", choice=0)
        await self.act(7, user="bob", op="withdraw")
        await self.act(6, user="bob", op="vote")
        self.assertEqual((await self.act(8, op="vote", choice=-1))["type"], "warning")
        self.clock.return_value = NOW + 601
        self.bot.update_card_message.side_effect = TimeoutError()
        await self.service.flush()
        self.bot.update_card_message.side_effect = None
        self.clock.return_value += 20
        await self.restart().flush()
        await self.service.flush()
        self.assertEqual(self.bot.update_card_message.await_count, 2)
        (mine,) = await self.service.for_member(self.cid, "alice")
        self.assertEqual((mine["status"], mine["participants"]), ("closed", 1))
        self.assertEqual(mine["mine"], "柠檬")
        self.assertEqual(mine["result"], "桃子  0 票\n柠檬  1 票")
        self.bot.send_card.assert_awaited_once()

    async def test_wrong_card_origin_group_or_member_and_early_recall(self):
        await self.begin()
        for invalid in (
            dict(chat="elsewhere"),
            dict(tenant="other"),
            dict(message="other"),
            dict(host="preview"),
            dict(user=""),
            dict(op="finish"),
            dict(entry="<at user_id='all'>"),
            dict(entry="私密"),
        ):
            self.assertEqual((await self.act(**invalid))["type"], "warning")
        with self.c.db.connect() as conn:
            write(conn, f"departed:{self.cid}:alice", 1)
        self.assertEqual((await self.act())["type"], "warning")
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        with self.assertRaises(ValueError):
            await self.service.member_action(other, "bob", self.token, "submit", NAME)
        with self.c.db.connect() as conn:
            recall_card(conn, self.cid, "om_card")
        self.assertEqual((await self.act(9, user="bob"))["type"], "warning")
        self.assertFalse(await self.service.for_member(self.cid, "bob"))

    async def test_membership_loss_during_initial_delivery(self):
        async def leave(*args, **kwargs):
            with self.c.db.connect() as conn:
                close_group(conn, self.cid)
            return "om_card"

        self.bot.send_card.side_effect = leave
        item = await self.begin()
        self.assertEqual((item["status"], item["message_id"]), ("cancelled", "om_card"))
        self.assertEqual((await self.act())["type"], "warning")
        self.assertFalse(await self.service.for_member(self.cid, "alice"))

    async def test_rejected_and_unconfirmed_sends_and_disabled_feature(self):
        disabled = CampaignService(
            self.c.config, self.c.conversation_repo, self.bot, self.c.runtime
        )
        with self.assertRaises(ValueError):
            await disabled.start(self.cid, CHAT, **self.start)
        self.bot.send_card.side_effect = TimeoutError()
        self.assertEqual((await self.begin())["delivery"], "uncertain")
        self.service = self.restart()
        self.assertEqual((await self.begin())["delivery"], "uncertain")
        self.bot.send_card.assert_awaited_once()
        self.bot.send_card.side_effect = DeliveryRejected()
        self.assertEqual((await self.begin(request_id="request-2"))["delivery"], "rejected")
        self.assertFalse(await self.service.for_member(self.cid, "alice"))


class CampaignHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_webhook_and_feishu_wire(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch("dafeiyu.app.LLMClient", return_value=FakeLLM()):
            app = create_app(config(Path(tmp.name) / "real-client.db"))
        c = app.state.container
        self.addAsyncCleanup(c.runtime.close)
        self.addAsyncCleanup(c.feishu.close)
        await c.feishu.http.aclose()
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, json={"code": 0, "data": {"message_id": "om_card"}})

        c.feishu.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        cid = await c.conversation_repo.get_or_create_conversation(CHAT)
        await c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)
        await c.system_repo.set_sys_cache("tenant_access_token", "fixture")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            body = dict(
                conversation_id=cid,
                request_id="first-name",
                title="第一罐朝霞",
                kind="naming",
                deadline=time.time() + 600,
            )
            self.assertEqual((await client.post("/gm/campaigns", json=body)).status_code, 401)
            response = await client.post(
                "/gm/campaigns", headers={"X-GM-Token": "admin-fixture"}, json=body
            )
            self.assertEqual(response.status_code, 200, response.text)
            token = response.json()["campaign"]["id"]
            post = json.loads(requests[0].content)
            self.assertEqual(post["uuid"], token)
            self.assertEqual(post["msg_type"], "interactive")
            form = json.loads(post["content"])["body"]["elements"][1]
            self.assertEqual(form["tag"], "form")
            payload = click(token, at=time.time())
            payload["schema"] = "2.0"
            payload["event"]["action"]["value"] = form["elements"][1]["behaviors"][0]["value"]
            reply = await client.post("/feishu/webhook", json=payload)
            self.assertIn("已保存", reply.json()["toast"]["content"])
            self.assertEqual(len(requests), 1)
            await c.services.campaigns.flush()
            self.assertEqual(requests[1].method, "PATCH")
            self.assertTrue(requests[1].url.path.endswith("/messages/om_card"))
            updated = json.loads(json.loads(requests[1].content)["content"])
            self.assertTrue(updated["config"]["update_multi"])
            self.assertNotIn(NAME, str(updated))
