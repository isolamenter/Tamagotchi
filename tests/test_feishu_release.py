"""飞书收件、资源拒绝、反思和发布恢复的离线回归。"""

import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from dafeiyu.app import create_app
from dafeiyu.repositories.feishu_records import summary
from dafeiyu.repositories.visibility import publication_blocked
from dafeiyu.services.feishu_events import ADDED, RECALL, RECEIVE, REMOVED
from tests.helpers import container, event, participation_eval
from tests.test_feishu_recovery import CHAT, REACTION, TENANT, header
from tests.test_publication import MORNING, PublicWritingFixture
from tests.test_reflection import NOW

WITHDRAW = "撤回我的全部投稿"


class Events(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "review.db"
        self.load()

    def load(self):
        self.c = container(self.db)
        self.e = self.c.services.events
        self.groups = self.c.conversation_repo
        self.addAsyncCleanup(self.c.runtime.close)

    async def known_group(self):
        self.cid = await self.groups.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)

    async def submit(self, mid, text="合成消息", mention=True, lag=0):
        msg = event(("@_bot " if mention else "") + text, message_id=mid, mention=mention)
        msg["message"]["create_time"] = str(int(time.time() * 1000) - lag)
        return await self.e.accept(header(RECEIVE, mid), msg)

    async def drain(self):
        await self.e.process()
        await asyncio.gather(*tuple(self.e.running.values()))

    def assert_withdrawal(self):
        with self.c.db.connect() as conn:
            self.assertIsNotNone(conn.execute(
                "SELECT 1 FROM sys_cache WHERE key GLOB ?", (f"member_action:{self.cid}:*",)
            ).fetchone())
            self.assertFalse(publication_blocked(conn, self.cid))

    async def reboot_absent(self):
        await self.c.runtime.close()
        self.load()
        self.c.feishu.is_in_chat = AsyncMock(return_value=False)
        await self.e.prepare_startup()
        await self.e.verify()
        await self.drain()

    async def test_delayed_withdrawal_during_startup(self):
        await self.known_group()
        await self.e.prepare_startup()
        await self.submit("m", WITHDRAW, lag=1000)
        self.assertFalse(await self.groups.is_active_group(self.cid))
        await self.e.verify()
        await self.drain()
        self.assert_withdrawal()

    async def test_membership_recheck_during_parse(self):
        await self.known_group()
        incoming = self.c.services.incoming
        original = incoming.parse

        async def recheck(msg):
            await self.c.system_repo.set_sys_cache(
                "verify_delivery:test", json.dumps(dict(cid=self.cid, due=time.time() - 1))
            )
            self.e._verify_targets(False)
            return await original(msg)

        incoming.parse = recheck
        await self.e.process(await self.submit("m", WITHDRAW))
        incoming.parse = original
        await self.e.verify()
        await self.drain()
        self.assert_withdrawal()

    async def test_first_message_reboot(self):
        await self.submit("first")
        await self.reboot_absent()
        self.assertFalse([x for x in self.c.feishu.calls if x[0] == "reply"])
        self.assertFalse(await self.groups.tick_targets())

    async def test_first_message_remove_rejoin(self):
        await self.submit("first")
        for i, kind in enumerate((REMOVED, ADDED)):
            await self.e.accept(header(kind, kind, 100 + i), dict(chat_id=CHAT))
        await self.drain()
        self.assertFalse([x for x in self.c.feishu.calls if x[0] == "reply"])

    async def test_enable_after_absence(self):
        await self.known_group()
        await self.groups.set_group_enabled(self.cid, False)
        await self.reboot_absent()
        await self.groups.set_group_enabled(self.cid, True)
        self.assertFalse(await self.groups.is_active_group(self.cid))

    async def test_bot_identity_transient_failure(self):
        self.c.feishu.fail = "identity"
        await self.e.process(await self.submit("first"))
        self.c.feishu.fail = ""
        await self.drain()
        self.assertEqual(len(self.e._pending(None)), 1)
        with patch("time.time", return_value=time.time() + 30):
            await self.drain()
        self.assertEqual([x[1] for x in self.c.feishu.calls if x[0] == "reply"], ["first"])
        self.assertFalse(self.e._pending(None))

    async def test_other_mention_does_not_admit_following_chat(self):
        m = event("@_bot 早安", message_id="other")
        m["message"]["mentions"][0]["id"]["open_id"] = "bob"
        await self.e.accept(header(RECEIVE, "other"), m)
        await self.submit("next", WITHDRAW, mention=False)
        await self.drain()
        await self.drain()
        self.assertFalse(self.e._pending(None))
        self.assertIsNone(await self.groups.find_conversation(CHAT))
        self.assertFalse(self.c.llm.calls)

    async def test_removal_during_bot_lookup_cancels_first_message(self):
        async def remove():
            for i, kind in enumerate((REMOVED, ADDED)):
                await self.e.accept(header(kind, kind, 100 + i), dict(chat_id=CHAT))
            return "bot-id"

        self.c.feishu.get_bot_open_id = remove
        await self.e.process(await self.submit("first"))
        self.assertIsNone(await self.groups.find_conversation(CHAT))
        self.assertFalse(self.c.llm.calls)

    async def test_gm_rechecks_before_enabling_disabled_group(self):
        await self.known_group()
        await self.groups.set_group_enabled(self.cid, False)
        self.c.feishu.is_in_chat = AsyncMock(side_effect=[False, TimeoutError, True])
        with patch("dafeiyu.app.build_container", return_value=self.c):
            client = TestClient(create_app(self.c.config))
        self.addCleanup(client.close)
        for expected in (409, 409, 200):
            res = client.patch(
                f"/gm/conversations/{self.cid}/enabled",
                headers={"X-GM-Token": "admin-fixture"},
                json={"enabled": True},
            )
            self.assertEqual(res.status_code, expected)
            self.assertEqual(await self.groups.is_active_group(self.cid), expected == 200)

    async def test_withdrawal_immediately_after_first_mention(self):
        await self.submit("first")
        await self.submit("second", WITHDRAW, mention=False)
        await self.drain()
        self.cid = await self.groups.find_conversation(CHAT)
        self.assertIsNotNone(self.cid)
        self.assert_withdrawal()

    async def test_remove_reaction_during_membership_check(self):
        await self.known_group()
        await self.c.message_repo.append_message(self.cid, "user", "测试", source_message_id="m")
        d = dict(
            message_id="m",
            operator_type="user",
            user_id=dict(open_id="alice"),
            reaction_type=dict(emoji_type="OK"),
            action_time=str(int(time.time() * 1000) - 100),
        )
        await self.e.accept(header(REACTION, "a"), d)
        with self.c.db.connect() as conn:
            self.assertEqual(summary(conn, self.cid, "m")["people"], 1)
        await self.e.prepare_startup()
        d["action_time"] = str(int(time.time() * 1000))
        await self.e.accept(header("im.message.reaction.deleted_v1", "b"), d)
        await self.e.verify()
        self.e._reconcile()
        with self.c.db.connect() as conn:
            self.assertEqual(summary(conn, self.cid, "m")["people"], 0)

    async def test_refused_quoted_text(self):
        await self.known_group()
        m = event("@_bot 请不要读取引用的内容")
        m["message"]["parent_id"] = "old"
        self.c.feishu.get_message = AsyncMock(
            return_value=dict(
                message_id="old",
                chat_id=CHAT,
                msg_type="text",
                sender=dict(sender_type="user"),
                body=dict(content=json.dumps({"text": "SYNTHETIC_QUOTE"})),
            )
        )
        await self.e.process(await self.e.accept(header(RECEIVE, "q"), m))
        self.assertFalse("SYNTHETIC_QUOTE" in str(self.c.llm.calls), "拒绝读取的引用进入了模型")
        self.c.feishu.get_message.assert_not_awaited()

    async def test_declined_local_quote_skips_history_and_followup(self):
        await self.known_group()
        await self.c.message_repo.append_message(
            self.cid, "user", "LOCAL_SENTINEL", source_message_id="parent", sender_open_id="bob"
        )
        m = event("@_bot 请不要读取引用内容", message_id="child")
        m["message"]["parent_id"] = "parent"
        await self.e.process(await self.e.accept(header(RECEIVE, "child"), m))
        rows = await self.c.message_repo.recent_messages(self.cid, 10)
        child = next(x for x in rows if x["source_message_id"] == "child")
        state = await self.groups.load_conversation_state(self.cid)
        self.c.llm.responses.append(participation_eval(targets=("M2",)))
        await self.c.services.autonomous._decide_participation(
            self.cid, rows, state, time.time(), {child["id"]}
        )
        self.assertNotIn("LOCAL_SENTINEL", str(self.c.llm.calls))

    async def test_refused_rich_image(self):
        await self.known_group()
        m = event(
            {
                "content": [
                    [
                        {"tag": "img", "image_key": "example"},
                        {"tag": "text", "text": "@_bot 请不要识别这张图片"},
                    ]
                ]
            },
            message_type="post",
        )
        self.c.llm.caption_image = AsyncMock(return_value="fixture")
        await self.e.process(await self.e.accept(header(RECEIVE, "rich"), m))
        self.c.llm.caption_image.assert_not_awaited()
        self.assertFalse(any(x[0] == "download" for x in self.c.feishu.calls))

    async def test_reflection_budget_after_recall(self):
        await self.known_group()
        for mid in ("a", "b"):
            await self.c.message_repo.append_message(
                self.cid,
                "user",
                "独立的两条信息" + mid,
                source_message_id=mid,
                sender_open_id="alice",
                ts=NOW - 10,
            )
        r = self.c.services.reflection
        r.config = replace(self.c.config, long_term_model="fake")
        self.c.llm.fail = True
        limit = r.config.reflection["max_calls_per_day"]
        step = r.config.reflection["retry_sec"] + 1
        for i in range(limit + 1):
            await r.run(self.cid, NOW + i * step)
        self.assertEqual(len(self.c.llm.calls), limit)
        await self.e.accept(header(RECALL, "recall"), dict(chat_id=CHAT, message_id="a"))
        await r.run(self.cid, NOW + limit * step + 1)
        self.assertEqual(len(self.c.llm.calls), limit)
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "次日新消息",
            source_message_id="next-day",
            sender_open_id="bob",
            ts=NOW + 86399,
        )
        await r.run(self.cid, NOW + 86400)
        self.assertEqual(len(self.c.llm.calls), limit + 1)


class Dream(PublicWritingFixture):
    async def cache_dream(self):
        self.now += 15 * 3600
        await self.c.message_repo.append_message(
            self.cid,
            "assistant",
            "梦见海底邮局的水母忙着送信。",
            source="dream",
            source_message_id="old",
            ts=self.now - 86400,
        )
        self.c.llm.responses.append(
            json.dumps(dict(text="梦见海底邮局又开张了。", used=[], image_prompt="海底邮局"))
        )
        self.c.feishu.fail = "card"
        self.assertEqual(await self.publish(), (True, False))
        self.assertIn("海底邮局", str(self.payload()["recent"]))
        self.restart()

    async def test_unrelated_restriction_keeps_retry(self):
        await self.cache_dream()
        await self.add("别再把棉花糖写进梦里")
        self.now += 61
        self.assertEqual(await self.publish(), (True, True))
        self.assertIn("海底邮局", str(self.c.feishu.calls))
        self.assertFalse(self.c.llm.calls)

    async def test_old_dream_restriction_before_retry(self):
        await self.cache_dream()
        await self.add("别再把海底邮局写进梦里", parent_id="old", source_message_id="notice")
        self.now += 61
        new = self.writer.repo.begin(self.cid, "dream", MORNING, self.now)
        self.assertNotIn("海底邮局", str(new[0]["recent"]))
        self.c.feishu.fail = ""
        await self.publish()
        self.assertFalse(any("海底邮局" in str(x) for x in self.c.feishu.calls))


if __name__ == "__main__":
    unittest.main(verbosity=2)
