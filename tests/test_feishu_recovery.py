"""Crash boundaries between durable acknowledgement, local history and Feishu receipts."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.app import build_container
from dafeiyu.repositories.house_repo import HouseRepository, set_member_policy
from dafeiyu.repositories.reflection_repo import write
from dafeiyu.services.feishu_events import JOINED, LEFT, RECALL, RECEIVE
from tests.helpers import FakeFeishu, FakeLLM, container, event

CHAT = "chat-fixture"
TENANT = "tenant-fixture"
REACTION = "im.message.reaction.created_v1"


def header(kind, event_id, stamp=1):
    return {
        "event_id": event_id,
        "event_type": kind,
        "create_time": str(stamp),
        "tenant_key": TENANT,
        "app_id": "fixture",
    }


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = container(Path(tmp.name) / "recovery.db")
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache(f"tenant:{CHAT}", TENANT)
        self.events = self.c.services.events
        self.messages = self.c.message_repo

    def restart(self, **changes):
        with (
            patch("dafeiyu.app.FeishuClient", return_value=FakeFeishu()),
            patch("dafeiyu.app.LLMClient", return_value=FakeLLM()),
        ):
            c = build_container(replace(self.c.config, **changes))
        self.addAsyncCleanup(c.runtime.close)
        return c

    async def receive(self, mid, event_id):
        return await self.events.accept(
            header(RECEIVE, event_id), event("@_bot 早上好", message_id=mid)
        )

    async def test_recover_before_processing_once_even_under_changed_event_id(self):
        key = await self.receive("om_wait", "first")
        self.assertTrue(key)
        self.assertFalse(await self.receive("om_wait", "second"))
        c = self.restart()
        await c.services.events.process(key)
        await c.services.events.process(key)
        self.assertFalse(await self.receive("om_wait", "third"))
        history = await c.message_repo.recent_messages(self.cid, 5)
        self.assertEqual([item["role"] for item in history], ["user", "assistant"])
        self.assertEqual(sum(call[0] == "reply" for call in c.feishu.calls), 1)

    async def test_merged_reply_reservation_covers_every_inbox_row(self):
        batch = ("om_first", "om_second")
        keys = []
        for mid in batch:
            keys.append(await self.receive(mid, mid))
            await self.messages.append_message(self.cid, "user", "早上好", source_message_id=mid)
        # A crash after sending, before the remote receipt, leaves both original
        # event handlers unfinished. The batch cannot turn into two new replies.
        uid = await self.messages.begin_delivery(
            self.cid, "text", batch[-1], source="direct", batch_ids=batch
        )
        c = self.restart()
        for key in keys:
            await c.services.events.process(key)
        self.assertFalse(c.llm.calls)
        self.assertFalse(c.feishu.calls)
        status = json.loads(await c.system_repo.get_sys_cache(f"delivery:{uid}"))
        self.assertEqual(status["status"], "uncertain")
        self.assertEqual(len(await c.message_repo.recent_messages(self.cid, 10)), 2)

    async def test_replayed_message_already_in_schema_three_before_link_cache(self):
        with self.c.db.connect() as conn:
            conn.execute(
                """INSERT INTO messages(conversation_id,role,content,source_message_id,ts)
                VALUES(?,'user','最初的原文','om_old',1)""",
                (self.cid,),
            )
        key = await self.receive("om_old", "redelivery")
        if key:
            await self.events.process(key)
        self.assertFalse(self.c.llm.calls)
        self.assertFalse(self.c.feishu.calls)
        self.assertEqual(len(await self.messages.recent_messages(self.cid, 10)), 1)

    async def test_recall_while_card_receipt_in_flight_preserves_audit_only(self):
        uid = await self.messages.begin_delivery(self.cid, "interactive", source="dream")
        await self.events.accept(
            header(RECALL, "recall"),
            {"chat_id": CHAT, "message_id": "om_dream", "chat_type": "group"},
        )
        await self.messages.finish_delivery(uid, "om_dream")
        mid = await self.messages.append_message(
            self.cid, "assistant", "已撤回的梦", source="dream", source_message_id="om_dream"
        )
        await self.messages.finish_delivery(uid, "om_dream", mid)
        self.assertIsNone(await self.messages.find_by_source_message_id(self.cid, "om_dream"))
        self.assertFalse(await self.messages.recent_messages(self.cid, 10))
        record = json.loads(await self.c.system_repo.get_sys_cache(f"delivery:{uid}"))
        self.assertEqual(record["platform_id"], "om_dream")

    async def test_recalled_file_removes_quoted_excerpt_and_derived_answer_after_restart(self):
        reply = self.c.services.reply
        attachment = event(
            {"file_key": "file-key", "file_name": "test.txt"},
            message_id="om_file",
            message_type="file",
            mention=False,
        )
        await reply.handle_message_event(attachment)
        self.c.feishu.download_file = AsyncMock(return_value="测试附件材料甲".encode())
        question = event("@_bot 读一下附件", message_id="om_question")
        question["message"]["parent_id"] = "om_file"
        self.c.llm.responses.append(
            json.dumps(dict(reply_mode="normal", reply="附件提到了材料甲", speaker_name=""))
        )
        await reply.handle_message_event(question)
        self.assertIn("测试附件材料甲", str(self.c.llm.chat_calls))
        self.assertIn("附件提到了材料甲", str(self.c.feishu.calls))
        await self.events.accept(
            header(RECALL, "withdraw-file"), {"chat_id": CHAT, "message_id": "om_file"}
        )
        c = self.restart()
        history, _ = await c.conversation_repo.load_conversation_context(self.cid)
        self.assertNotIn("材料甲", str(history))
        self.assertFalse(await c.system_repo.get_sys_cache(f"media:{self.cid}:om_file"))

    async def test_recall_in_decision_prevents_sending_original_to_chat_model(self):
        original = self.c.llm.chat_json

        async def decide(messages, **options):
            if "memory_query" in options.get("response_schema", {}).get("properties", {}):
                await self.events.accept(
                    header(RECALL, "withdraw-input"),
                    {"chat_id": CHAT, "message_id": "om_input"},
                )
            return await original(messages, **options)

        self.c.llm.chat_json = decide
        await self.c.services.reply.handle_message_event(
            event("@_bot 测试问句乙", message_id="om_input")
        )
        self.assertTrue(await self.messages.is_recalled(self.cid, "om_input"))
        self.assertIn("测试问句乙", str(self.c.llm.calls))
        self.assertFalse(self.c.llm.chat_calls)
        self.assertFalse(any(call[0] == "reply" for call in self.c.feishu.calls))

    async def test_no_credit_applies_to_house_when_someone_else_supplied_the_evidence(self):
        await self.messages.append_message(
            self.cid, "user", "你好", sender_open_id="alice", sender_name="小林"
        )
        bob = await self.messages.append_message(
            self.cid, "user", "晚上一起看星星", sender_open_id="bob", sender_name="阿哲"
        )
        named = await self.messages.append_message(
            self.cid, "assistant", "小林在看星星", source="diary", source_message_id="om_named"
        )
        await self.messages.append_message(
            self.cid, "assistant", "满天都是星星", source="dream", source_message_id="om_anon"
        )
        house = HouseRepository(
            self.c.db,
            replace(self.c.config, house_url="https://example.invalid", feishu_tenant_key=TENANT),
        )
        with self.c.db.connect() as conn:
            write(conn, f"published_refs:{self.cid}:{named}", [bob])
        self.assertEqual(len(house.book(self.cid, CHAT, "bob")["entries"]), 2)
        with self.c.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            set_member_policy(conn, self.cid, "alice", no_credit=True)
        entries = house.book(self.cid, CHAT, "bob")["entries"]
        self.assertEqual([e["text"] for e in entries], ["满天都是星星"])

    async def test_reaction_chat_must_match_when_known_and_when_reconciled_later(self):
        async def react(mid, chat):
            await self.events.accept(
                header(REACTION, "react-" + mid),
                dict(
                    message_id=mid,
                    chat_id=chat,
                    operator_type="user",
                    user_id={"open_id": "user"},
                    reaction_type={"emoji_type": "SMILE"},
                    action_time="123",
                ),
            )

        await self.messages.append_message(self.cid, "user", "文字", source_message_id="om_known")
        await react("om_known", "other-group")
        await react("om_wait", "other-group")
        await self.messages.append_message(self.cid, "user", "文字", source_message_id="om_wait")
        self.events._reconcile()
        self.assertEqual(await self.messages.feedback(self.cid, ["om_known", "om_wait"]), {})
        await self.messages.append_message(self.cid, "user", "文字", source_message_id="om_right")
        await react("om_right", CHAT)
        valid = await self.messages.feedback(self.cid, ["om_right"])
        self.assertEqual(valid["om_right"]["people"], 1)

    async def test_out_of_order_departures_and_rejoins_keep_latest_action(self):
        key = f"departed:{self.cid}:alice"
        for i, (kind, stamp, departed) in enumerate(
            [
                (LEFT, 200, True),
                (LEFT, 100, True),
                (JOINED, 150, True),
                (JOINED, 250, False),
                (LEFT, 230, False),
                (LEFT, 260, True),
            ]
        ):
            await self.events.accept(
                header(kind, f"member-{i}", stamp),
                dict(chat_id=CHAT, users=[dict(user_id={"open_id": "alice"})]),
            )
            self.assertEqual(bool(await self.c.system_repo.get_sys_cache(key)), departed, stamp)

    async def test_pending_message_cannot_be_processed_by_another_app_or_tenant(self):
        for mid, changes in (
            ("om_app", {"feishu_app_id": "other-app"}),
            ("om_tenant", {"feishu_tenant_key": "other-tenant"}),
        ):
            key = await self.receive(mid, mid)
            self.assertTrue(key)
            c = self.restart(**changes)
            await c.services.events.process(key)
            self.assertFalse(c.feishu.calls, mid)
            self.assertFalse(c.llm.calls, mid)
            self.assertFalse(await self.messages.recent_messages(self.cid, 5))
