"""Only verified groups can produce model requests and Feishu deliveries."""

import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from dafeiyu.app import create_app
from dafeiyu.integrations.feishu_client import DeliveryRejected, FeishuClient
from tests.helpers import container, event


class GroupAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = container(str(Path(tmp.name) / "groups.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.groups = self.c.conversation_repo
        self.chat = "chat-fixture"

    def history(self, chat, kind=None):
        with self.c.db.connect() as conn:
            cid = conn.execute(
                "INSERT INTO conversations(chat_id,created_at) VALUES(?,1)", (chat,)
            ).lastrowid
            if kind:
                conn.execute(
                    "INSERT INTO sys_cache(key,val) VALUES(?,?)", (f"chat_type:{cid}", kind)
                )
            return cid

    async def test_only_confirmed_groups_are_scheduled(self):
        unknown = self.history(self.chat)
        private = self.history("private", "p2p")
        disabled = self.history("disabled", "disabled")
        for cid in (unknown, private, disabled):
            await self.c.message_repo.append_message(cid, "user", "原文", sender_open_id="alice")
            self.assertFalse(await self.groups.is_active_group(cid))
        with self.assertLogs("dafeiyu", "WARNING") as logs:
            await self.c.services.autonomous.tick_all_conversations()
        self.assertIn(f"conversation={unknown}", " ".join(logs.output))
        self.assertFalse(self.c.runtime.background_tasks)
        self.assertFalse(self.c.llm.calls)
        self.assertFalse(self.c.feishu.calls)
        self.assertFalse(await self.groups.set_group_enabled(unknown, True))
        self.assertFalse(await self.groups.set_group_enabled(private, True))
        self.assertEqual(await self.groups.get_or_create_conversation(self.chat), unknown)
        self.assertFalse(await self.groups.is_active_group(unknown))
        await self.c.services.reply.handle_message_event(event("新原文", mention=False))
        await self.c.services.observer.flush_all()
        self.assertEqual(await self.groups.tick_targets(), [{"id": unknown, "chat_id": self.chat}])
        self.assertEqual(len(await self.c.message_repo.recent_messages(unknown, 10)), 2)
        self.assertEqual(len(await self.groups.get_gm_conversations()), 3)

    async def test_unverified_and_unaddressed_events_do_not_download_or_caption(self):
        self.c.llm.caption_image = AsyncMock()
        self.history("private", "p2p")
        self.history("disabled", "disabled")
        for content, message_type in [
            ({"image_key": "key"}, "image"),
            ({"content": [[{"tag": "img", "image_key": "key"}]]}, "post"),
        ]:
            for chat, kind, mention in [
                ("new", "p2p", True),
                ("new", "", True),
                ("new", "unknown", True),
                ("new", "group", False),
                ("private", "group", True),
                ("disabled", "group", True),
            ]:
                value = event(content, message_type=message_type, chat_type=kind, mention=mention)
                value["message"]["chat_id"] = chat
                await self.c.services.reply.handle_message_event(value)
        self.assertIsNone(await self.groups.find_conversation("new"))
        automated = event("@_bot 群聊自动通知")
        automated["sender"]["sender_type"] = "app"
        await self.c.services.reply.handle_message_event(automated)
        self.assertIsNone(await self.groups.find_conversation(self.chat))
        self.assertFalse(self.c.feishu.calls)
        self.assertFalse(self.c.feishu.member_calls)
        self.c.llm.caption_image.assert_not_awaited()
        await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        self.assertEqual(len(await self.groups.tick_targets()), 1)

    async def test_pending_during_download_disable_prevents_caption_and_delivery(self):
        cid = await self.groups.get_or_create_conversation(self.chat)
        other = await self.groups.get_or_create_conversation("other")
        self.c.llm.caption_image = AsyncMock()

        async def download(*args):
            self.assertTrue(self.c.runtime.input_pending(cid))
            self.assertFalse(self.c.runtime.input_pending(other))
            await self.groups.set_group_enabled(cid, False)
            return b"\x89PNG\r\n\x1a\nfixture"

        self.c.feishu.download_image = download
        await self.c.services.reply.handle_message_event(
            event({"image_key": "key"}, message_type="image")
        )
        self.assertFalse(self.c.runtime.input_pending(cid))
        self.c.llm.caption_image.assert_not_awaited()
        self.assertFalse(self.c.llm.calls)
        self.assertFalse(self.c.feishu.reactions)
        self.assertEqual(await self.c.message_repo.recent_messages(cid, 10), [])
        restarted = container(self.c.db.path)
        self.addAsyncCleanup(restarted.runtime.close)
        await restarted.services.reply.handle_message_event(event("@_bot 你好"))
        self.assertFalse(restarted.feishu.calls)
        self.assertFalse(await restarted.conversation_repo.is_active_group(cid))
        self.assertTrue(await restarted.conversation_repo.set_group_enabled(cid, True))
        self.assertTrue(await restarted.conversation_repo.is_active_group(cid, self.chat))

    async def test_late_input_prevents_intention_delivery_and_releases_reservation(self):
        cid = await self.groups.get_or_create_conversation(self.chat)
        outcomes = []

        async def record(cid, ids, reason, *, version=None):
            outcomes.append(reason)
            if reason == "uncertain":
                self.c.runtime.observer_revision[cid] = 1

        self.c.services.reflection.record = record
        with self.assertRaises(DeliveryRejected):
            await self.c.services.delivery.send(cid, self.chat, "邀请", used_intentions=("id",))
        self.assertEqual(outcomes, ["uncertain", "rejected"])
        with self.assertRaises(DeliveryRejected):
            await self.c.services.delivery.send(cid, "other", "误发")
        self.assertFalse(self.c.feishu.calls)

    async def test_disable_while_direct_decision_runs_stops_generation(self):
        cid = await self.groups.get_or_create_conversation(self.chat)
        model = self.c.llm.chat_json

        async def decide(*args, **kwargs):
            result = await model(*args, **kwargs)
            await self.groups.set_group_enabled(cid, False)
            return result

        self.c.llm.chat_json = decide
        await self.c.services.reply.handle_message_event(event("@_bot 你还记得我吗"))
        await asyncio.gather(*self.c.runtime.background_tasks)
        self.assertEqual(len(self.c.llm.calls), 1)
        self.assertFalse(self.c.llm.chat_calls)
        self.assertEqual(self.c.feishu.calls, [("identity",)])
        self.assertFalse(any(op == "delete" for op, *_ in self.c.feishu.reactions))

    async def test_pending_during_observer_flush_and_parent_links_survive(self):
        cid = await self.groups.get_or_create_conversation(self.chat)
        await self.c.message_repo.append_message(
            cid, "assistant", "做梦", source="dream", source_message_id="dream"
        )
        observer = event("接梦", message_id="part", mention=False)
        observer["message"]["parent_id"] = "dream"
        await self.c.services.reply.handle_message_event(observer)
        self.assertTrue(self.c.runtime.input_pending(cid))
        append = self.c.message_repo.append_observer_batch

        async def flush(cid, items):
            self.assertTrue(self.c.runtime.input_pending(cid))
            await append(cid, items)

        self.c.message_repo.append_observer_batch = flush
        direct = event("@_bot 继续", message_id="next")
        direct["message"]["parent_id"] = "part"
        await self.c.services.reply.handle_message_event(direct)
        self.assertFalse(self.c.runtime.input_pending(cid))
        rows = await self.c.message_repo.recent_messages(cid, 10)
        self.assertEqual(len(rows), 4)
        for prev, row in pairwise(rows):
            link = await self.c.system_repo.get_sys_cache(f"parent:{cid}:{row['id']}")
            self.assertEqual(json.loads(link)["id"], prev["id"])
            self.assertTrue(json.loads(link)["dream"])

    async def test_gm_actions_and_enablement_require_a_known_group(self):
        private = self.history("private", "p2p")
        unknown = self.history("unknown")
        cid = self.history(self.chat, "group")
        with patch("dafeiyu.app.build_container", return_value=self.c):
            client = TestClient(create_app(self.c.config))
        self.addCleanup(client.close)
        path = f"/gm/conversations/{cid}/enabled"
        self.assertEqual(client.patch(path, json={"enabled": False}).status_code, 401)
        client.headers["X-GM-Token"] = "admin-fixture"
        self.assertEqual(client.patch(path, json={"enabled": False}).status_code, 200)
        for item in (private, unknown, cid):
            for action in ("dream", "diary", "speak", "tick", "text"):
                body = {"conversation_id": item}
                if action == "text":
                    body["text"] = "不能发送"
                self.assertEqual(client.post(f"/gm/{action}", json=body).status_code, 409)
        for item in (private, unknown):
            response = client.patch(f"/gm/conversations/{item}/enabled", json={"enabled": True})
            self.assertEqual(response.status_code, 409)
        self.assertEqual(client.patch(path, json={"enabled": True}).status_code, 200)
        self.assertFalse(self.c.feishu.calls)
        self.assertFalse(self.c.llm.calls)

    async def test_incomplete_text_receipt_is_uncertain_and_cannot_replay(self):
        cid = await self.groups.get_or_create_conversation(self.chat)
        day, _ = self.c.state_domain.local_date_hour(time.time())
        await self.c.system_repo.set_sys_cache(
            f"daily_diary:{cid}",
            json.dumps({"date": day, "ready": True, "text": "日记", "evidence": []}),
        )
        self.c.services.autonomous.config = replace(self.c.config, card_enabled=False)
        self.c.feishu.send_text = AsyncMock(return_value="")
        diary = next(e for e in self.c.config.scheduled_events if e["kind"] == "diary")
        scheduled = self.c.services.scheduled
        with self.assertRaisesRegex(RuntimeError, "message_id"):
            await scheduled.speak(cid, self.chat, diary, day)
        self.assertEqual((await scheduled.status(cid))["diary"]["status"], "uncertain")
        self.assertEqual(await self.c.message_repo.recent_messages(cid, 10), [])
        with self.assertRaisesRegex(ValueError, "发送状态不明"):
            await scheduled.speak(cid, self.chat, diary, day)
        self.c.feishu.send_text.assert_awaited_once()
        client = FeishuClient(self.c.config, self.c.system_repo, self.c.runtime)
        self.addAsyncCleanup(client.close)
        client._authed_request = AsyncMock(return_value={"code": 0, "data": {}})
        for send in (client.send_text, client.reply_text):
            with self.assertRaisesRegex(RuntimeError, "message_id") as error:
                await send("id", "text")
            self.assertNotIsInstance(error.exception, DeliveryRejected)
