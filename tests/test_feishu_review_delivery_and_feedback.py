"""Acceptance expectations for Feishu. Run with PYTHONPATH set to the project root."""

import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.feishu_records import daily_feedback
from dafeiyu.repositories.visibility import put, value
from dafeiyu.services.feishu_events import RECALL, RECEIVE
from tests.helpers import container, event
from tests.test_daily_life import result
from tests.test_feishu_recovery import CHAT, REACTION, TENANT, header
from tests.test_reflection import NOW


class DeliveryReview(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        # Wait for background acknowledgements and sticker selection before
        # the temporary WAL directory is removed.
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = container(str(Path(tmp.name) / "review.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)
        self.events = self.c.services.events

    async def receive(self, eid="request", thread=""):
        msg = event("@_bot 测试当轮信息", message_id="a")
        msg["message"]["thread_id"] = thread
        return await self.events.accept(header(RECEIVE, eid), msg)

    async def recall(self, mid):
        await self.events.accept(
            header(RECALL, "recall-" + mid), dict(chat_id=CHAT, message_id=mid)
        )

    async def test_01_no_new_embedding_after_recall_in_decision(self):
        original = self.c.llm.chat_json
        seen = []

        async def embed(query, **options):
            seen.append(query)
            return [1.0, 0.0, 0.0]

        async def decision(*args, **kw):
            response = await original(*args, **kw)
            if kw.get("decision"):
                await self.recall("a")
                self.c.llm.embed_text = embed
            return response

        self.c.llm.chat_json = decision
        await self.events.process(await self.receive())
        self.assertNotIn("测试当轮信息", seen, "撤回生效后不应再向向量服务发原文")

    async def test_02_gm_generated_speech_must_not_outlive_source(self):
        await self.c.message_repo.append_message(
            self.cid, "user", "甲标记已出现", sender_open_id="alice", source_message_id="a"
        )

        async def answer(messages, **kw):
            if "甲标记已出现" in str(messages):
                await self.recall("a")
                return json.dumps(dict(reply_mode="normal", reply="看到了甲标记", speaker_name=""))
            return json.dumps(dict(reply_mode="normal", reply="在呢", speaker_name=""))

        self.c.llm.chat_json = answer
        try:
            await self.c.services.autonomous.proactive_speak(self.cid, CHAT, "来一句")
        except DeliveryRejected:
            pass
        self.assertNotIn("甲标记", str(self.c.feishu.calls), "GM 生成中撤回后仍投递旧稿")

    async def test_03_reenable_must_not_resurrect_old_generation(self):
        original = self.c.llm.chat_json

        async def answer(*args, **kw):
            response = await original(*args, **kw)
            if not kw.get("decision"):
                await self.c.conversation_repo.set_group_enabled(self.cid, False)
                await self.c.conversation_repo.set_group_enabled(self.cid, True)
            return response

        self.c.llm.chat_json = answer
        await self.events.process(await self.receive())
        self.assertEqual(
            [c for c in self.c.feishu.calls if c[0] == "reply"],
            [],
            "群停用后，即使重新启用，先前在途回复仍须作废",
        )

    async def assert_processed_or_recoverable(self):
        sent = [c for c in self.c.feishu.calls if c[0] == "reply"]
        waiting = self.events._pending(None)
        receipts = await self.c.message_repo.delivery_review(self.cid, 5)
        retry = await self.receive(eid="retry", thread="A")
        self.assertTrue(
            sent or waiting or receipts or retry,
            "无回复、无待处理记录、无投递记录，换事件 ID 也被拦截",
        )

    async def test_04_unrelated_recall_keeps_direct_question(self):
        await self.c.message_repo.append_message(
            self.cid, "user", "无关话题", sender_open_id="bob", thread_id="B", source_message_id="b"
        )
        original = self.c.llm.chat_json

        async def decision(*args, **kw):
            response = await original(*args, **kw)
            if kw.get("decision"):
                await self.recall("b")
            return response

        self.c.llm.chat_json = decision
        await self.events.process(await self.receive(thread="A"))
        await self.assert_processed_or_recoverable()

    async def test_05_pre_send_write_error_must_not_lose_message(self):
        key = await self.receive(thread="A")
        with patch.object(
            self.c.message_repo,
            "begin_delivery",
            AsyncMock(side_effect=OSError("synthetic SQLite write failure")),
        ):
            await self.events.process(key)
        await self.assert_processed_or_recoverable()

    async def test_06_delayed_old_message_cannot_prove_current_membership(self):
        self.c.feishu.is_in_chat = AsyncMock(side_effect=TimeoutError)
        await self.events.verify(True)
        self.assertFalse(await self.c.conversation_repo.is_active_group(self.cid))
        old = event("@_bot 旧通知", message_id="delayed")
        stamp = int(1000 * (time.time() - 86400))
        old["message"]["create_time"] = str(stamp)
        key = await self.events.accept(header(RECEIVE, "delayed", stamp), old)
        if key:
            await self.events.process(key)
        enabled = await self.c.conversation_repo.is_active_group(self.cid)
        self.assertFalse(enabled, f"未获新资格证明，旧事件已恢复群并触发 {self.c.feishu.calls}")

    async def test_07_feedback_limit_must_not_skip_unseen_entries(self):
        with patch("time.time", return_value=NOW):
            cfg = replace(
                self.c.config,
                long_term_model="sol",
                reflection={**self.c.config.reflection, "daily_life": True},
            )
            self.c.services.daily_life.config = self.c.services.reflection.config = cfg
            for idx in range(31):
                mid = f"x{idx}"
                await self.c.message_repo.append_message(
                    self.cid, "user", "文字" + mid, sender_open_id="alice", source_message_id=mid
                )
                await self.events.accept(
                    header(REACTION, "r" + mid),
                    dict(
                        message_id=mid,
                        user_id={"open_id": "b"},
                        reaction_type={"emoji_type": "SMILE"},
                        operator_type="user",
                        action_time=str(int(NOW * 1000)),
                    ),
                )
            self.c.llm.responses.append(result())
            await self.c.services.daily_life.run(self.cid)
            request = json.loads(self.c.llm.calls[0][-1]["content"])
            with self.c.db.connect() as conn:
                later = daily_feedback(conn, self.cid, NOW + 86400)
            targets = {r["target"] for r in request.get("interactions", []) + later}
            self.assertEqual(len(targets), 31, "未送入模型的表情也被标为已处理")

    async def test_08_unrelated_recall_preserves_independent_diary(self):
        await self.c.message_repo.append_message(
            self.cid, "user", "撤回我", sender_open_id="alice", source_message_id="a"
        )
        mid = await self.c.message_repo.append_message(
            self.cid, "user", "日记素材", sender_open_id="bob", source_message_id="b"
        )
        dkey = f"daily_diary:{self.cid}"
        skey = f"scheduled:{self.cid}:diary"
        with self.c.db.connect() as conn:
            put(
                conn,
                dkey,
                dict(
                    text="日记素材",
                    date="2026-12-29",
                    ready=True,
                    evidence=[dict(message_id=mid, quote="日记素材")],
                ),
            )
            put(conn, skey, dict(date="2026-12-29", status="ready", text="日记素材", refs=[mid]))
        await self.recall("a")
        with self.c.db.connect() as conn:
            draft = value(conn, dkey)
            status = json.loads(value(conn, skey))["status"]
        self.assertTrue(draft and status != "skipped", f"独立稿件被移除，状态 {status}")

    async def test_09_failed_withdrawal_persistence_blocks_publication_until_review(self):
        from dafeiyu.domain.consolidation import DiaryNotReady

        mid = await self.c.message_repo.append_message(
            self.cid,
            "user",
            "准备买一把蓝伞",
            sender_open_id="alice",
            source_message_id="om_umbrella",
        )
        day, _ = self.c.state_domain.local_date_hour(time.time())
        with self.c.db.connect() as conn:
            put(
                conn,
                f"daily_diary:{self.cid}",
                dict(
                    date=day,
                    ready=True,
                    text="今天听说有人准备买一把蓝伞",
                    evidence=[dict(message_id=mid, quote="准备买一把蓝伞")],
                ),
            )
        request = event("@_bot 撤回我的全部投稿", sender="alice", message_id="privacy-now")
        key = await self.events.accept(header(RECEIVE, "request-privacy"), request)
        self.assertTrue(key)
        with patch(
            "dafeiyu.repositories.campaign_repo.revoke_contributions",
            side_effect=OSError("synthetic write failure"),
        ) as write:
            await self.events.process(key)
        write.assert_called_once()
        self.assertTrue(self.events._pending(None))
        diary = next(job for job in self.c.config.scheduled_events if job["kind"] == "diary")
        try:
            await self.c.services.scheduled.speak(self.cid, CHAT, diary, day)
        except DiaryNotReady:
            pass
        self.assertNotIn(
            "蓝伞", str(self.c.feishu.calls), "撤回投稿失败，尚有待核对原文，旧日记仍发出"
        )
