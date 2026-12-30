"""飞书撤回与本人限制的离线回归。仅使用临时数据库和 tests.helpers 的模拟集成。"""

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.domain.consolidation import DiaryNotReady
from dafeiyu.repositories.house_repo import HouseRepository, set_member_policy
from dafeiyu.services.feishu_events import RECALL, RECEIVE
from tests.helpers import container, event

CHAT = "chat-fixture"
TENANT = "tenant-fixture"
NOW = datetime(2026, 12, 29, 11, tzinfo=UTC).timestamp()


def header(kind, event_id):
    return dict(
        app_id="fixture",
        tenant_key=TENANT,
        event_type=kind,
        event_id=event_id,
        create_time=str(int(NOW * 1000)),
    )


def answer(text):
    return json.dumps(dict(reply_mode="normal", reply=text, speaker_name=""), ensure_ascii=False)


class FeishuPrivacyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        # Wait for background acknowledgements and sticker selection before
        # the temporary WAL directory is removed.
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))

    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.c = container(Path(directory.name) / "privacy.db")
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache(f"tenant:{CHAT}", TENANT)
        self.events = self.c.services.events
        self.messages = self.c.message_repo

    async def receive(self, msg):
        mid = msg["message"]["message_id"]
        key = await self.events.accept(header(RECEIVE, "event-" + mid), msg)
        self.assertTrue(key, "合成群消息应当被接收")
        await self.events.process(key)

    async def recall(self, mid):
        await self.events.accept(
            header(RECALL, "recall-" + mid), dict(chat_id=CHAT, message_id=mid)
        )
        self.assertTrue(await self.messages.is_recalled(self.cid, mid))

    async def test_file_recalled_after_parse_before_batch_cannot_reenter_chat(self):
        marker = "测试附件材料甲"
        await self.receive(
            event(
                {"file_key": "file-key", "file_name": "example.txt"},
                message_id="om_file",
                message_type="file",
                mention=False,
            )
        )
        self.c.feishu.download_file = AsyncMock(return_value=marker.encode())
        question = event("@_bot 读一下附件", message_id="om_question")
        question["message"]["parent_id"] = "om_file"
        original = self.c.llm.chat_json

        async def model(messages, **options):
            if not options.get("decision") and marker in str(messages):
                self.c.llm.responses.append(answer("刚才文件提到了" + marker))
            return await original(messages, **options)

        self.c.llm.chat_json = model
        # 模拟同群上一批仍在发送。让新问题完成解析，精确在出队前撤回附件。
        async with self.c.runtime.chat_lock(self.cid):
            task = asyncio.create_task(self.receive(question))
            async with asyncio.timeout(3):
                while not self.c.runtime.chat_pending_messages.get(self.cid):
                    await asyncio.sleep(0.001)
            self.c.feishu.download_file.assert_awaited_once()
            self.assertFalse(self.c.llm.calls)
            await self.recall("om_file")
        await asyncio.wait_for(task, timeout=3)
        history, _ = await self.c.conversation_repo.load_conversation_context(self.cid)
        checks = {
            "模型请求": self.c.llm.calls,
            "飞书投递": self.c.feishu.calls,
            "可用历史": history,
        }
        self.assertEqual(
            [label for label, data in checks.items() if marker in str(data)],
            [],
            "排队期间已撤回的附件节选不能在出队后重新使用",
        )

    async def test_recalling_quoted_original_also_excludes_assistant_restatement(self):
        marker = "蓝萝卜汽水暗号"
        await self.receive(event(marker, message_id="om_original", mention=False))
        msg = event("@_bot 刚才说的是什么？", sender="bob", message_id="om_quote")
        msg["message"]["parent_id"] = "om_original"
        self.c.llm.responses.append(answer("刚才说的是" + marker + "哦"))
        await self.receive(msg)
        self.assertIn(marker, str(self.c.llm.chat_calls[-1]))
        self.assertIn(marker, str(self.c.feishu.calls))
        await self.recall("om_original")
        history, _ = await self.c.conversation_repo.load_conversation_context(self.cid)
        before = len(self.c.llm.chat_calls)
        await self.receive(event("@_bot 继续说说", message_id="om_next", sender="bob"))
        self.assertGreater(len(self.c.llm.chat_calls), before)
        checks = {"可用历史": history, "后续聊天请求": self.c.llm.chat_calls[before:]}
        self.assertEqual(
            [label for label, data in checks.items() if marker in str(data)],
            [],
            "引用链中的机器人复述不能让原文在撤回后继续进入聊天",
        )

    async def test_no_public_detail_cannot_be_published_using_another_persons_reference(self):
        marker = "去南极找藏宝图"
        self.assertFalse(self.c.config.daily_life_enabled)
        with self.c.db.connect() as conn:
            set_member_policy(conn, self.cid, "alice", no_public=True)
        await self.messages.append_message(
            self.cid,
            "user",
            "我在准备" + marker,
            sender_open_id="alice",
            source_message_id="om_private",
            ts=NOW - 60,
        )
        other = await self.messages.append_message(
            self.cid,
            "user",
            "今天好开心",
            sender_open_id="bob",
            source_message_id="om_public",
            ts=NOW - 59,
        )
        original = self.c.llm.chat_json

        async def model(messages, **options):
            # 模拟模型把同批内容混写，但只为公开的那部分引用合法证据。
            # 若写作请求没收到禁止公开的细节，模拟模型也不会自行写出这些细节。
            payload = json.loads(messages[-1]["content"])
            article = None
            if payload.get("diary_enabled"):
                text = "今天好开心"
                if marker in str(payload):
                    text += "，听说有人准备" + marker
                article = dict(text=text, evidence=[dict(message_id=other, quote="今天好开心")])
            self.c.llm.responses.append(json.dumps(dict(aliases=[], cards=[], diary=article)))
            return await original(messages, **options)

        self.c.llm.chat_json = model
        with patch("time.time", return_value=NOW):
            await self.c.services.consolidation.maybe_consolidate(self.cid, NOW)
            self.assertTrue(self.c.llm.calls, "应实际进入独立整理流程")
            day, _ = self.c.state_domain.local_date_hour(NOW)
            diary = next(e for e in self.c.config.scheduled_events if e["kind"] == "diary")
            try:
                await self.c.services.scheduled.speak(self.cid, CHAT, diary, day)
            except DiaryNotReady:
                pass  # 跳过含受限信息的稿件也符合预期。
        self.assertNotIn(
            marker,
            str(self.c.feishu.calls),
            "引用其他群友的合格证据不能让禁止公开的细节进入日记正文",
        )

    async def test_first_message_no_credit_applies_to_already_published_name(self):
        name = "蓝乌贼"
        await self.messages.append_message(
            self.cid,
            "assistant",
            "我和蓝乌贼一起去的",
            source_message_id="om_named",
            source="diary",
        )
        await self.messages.append_message(
            self.cid,
            "assistant",
            "匿名故事",
            source_message_id="om_anon",
            source="dream",
        )
        self.c.feishu.member_names["alice"] = name
        house = HouseRepository(
            self.c.db,
            replace(self.c.config, feishu_tenant_key=TENANT, house_url="https://example.invalid"),
        )
        self.assertIn(name, str(house.book(self.cid, CHAT, "bob")))
        await self.receive(event("@_bot 别在日记里写我的名字", message_id="om_privacy"))
        self.assertTrue(house.personal(self.cid, CHAT, "alice")["preferences"]["no_credit"])
        entries = house.book(self.cid, CHAT, "bob")["entries"]
        self.assertEqual(
            [entry["text"] for entry in entries],
            ["匿名故事"],
            "首次发言才查到的姓名也应从小屋旧稿排除，并保留匿名作品",
        )


if __name__ == "__main__":
    unittest.main()
