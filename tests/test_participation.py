import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

from dafeiyu.domain.participation import allowed_echo, decide
from dafeiyu.domain.reply import GeneratedReply
from tests.helpers import container, event, participation_eval


def choice(**kwargs):
    return participation_eval(reason="接话", topic="缓存", **kwargs)


class ParticipationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.c = container(str(Path(temp.name) / "group.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.chat = "chat-fixture"
        self.cid = await self.c.conversation_repo.get_or_create_conversation(self.chat)
        self.auto = self.c.services.autonomous
        self.auto.scheduled.maybe_publish = AsyncMock(return_value=(False, False))
        self.auto.config = replace(
            self.c.config, followup_debounce_sec=0.03, followup_min_gap_sec=0.01
        )

    async def seed(self, age=10):
        ts = time.time() - age
        await self.c.message_repo.append_message(
            self.cid, "assistant", "先用 SQLite", ts=ts, source_message_id="fish"
        )
        await self.c.conversation_repo.mutate_state(self.cid, lambda s: {**s, "last_reply_ts": ts})

    async def observe(self, mid, text, sender="alice", parent=""):
        msg = event(text, sender=sender, message_id=mid, mention=False)
        msg["message"]["parent_id"] = parent
        await self.c.services.reply.handle_message_event(msg)

    async def drain(self):
        await asyncio.wait_for(self.auto.followups[self.cid].task, 2)

    async def test_followup_merges_messages_and_focuses_crossed_topic(self):
        await self.seed()
        self.c.llm.responses.extend(
            [
                choice(continuation=0.97, targets=["M3", "M1"]),
                GeneratedReply.wrap_plain_text("本地缓存够了"),
            ]
        )
        recall = AsyncMock(return_value="")
        self.auto.memory.build_recall_block = recall
        await self.observe("a", "那缓存呢", parent="fish")
        await self.observe("b", "吃火锅", "bob")
        await self.observe("c", "只在一台机器上")
        self.assertFalse(await self.auto.maybe_interject(self.cid, self.chat))
        await self.drain()
        self.assertEqual(self.c.feishu.calls, [("text", self.chat, "本地缓存够了")])
        self.assertEqual(len(self.c.llm.calls), 2)
        self.assertIn("回复 M4 大肥鱼：先用 SQLite", self.c.llm.calls[0][-1]["content"])
        focus = self.c.llm.chat_calls[0][-1]["content"]
        self.assertNotIn("吃火锅", focus)
        self.assertIn("那缓存呢", focus)
        self.assertEqual(recall.call_args.kwargs["subject_ids"], {"alice"})
        self.assertNotIn("火锅", recall.call_args.kwargs["query"])
        self.assertEqual(self.c.runtime.stats(self.cid).fast_sent, 1)

    async def test_only_explicit_bot_quote_wakes_outside_window(self):
        await self.seed(200)
        await self.observe("a", "吃什么")
        await self.observe("b", "火锅", "bob", "a")
        self.assertNotIn(self.cid, self.auto.followups)
        self.c.llm.responses.append(choice(continuation=0.99, action="reaction", reaction="HEART"))
        await self.observe("c", "谢谢", parent="fish")
        await self.drain()
        self.assertIn("回复 M3", self.c.llm.calls[0][-1]["content"])
        self.assertEqual(self.c.feishu.reactions, [("add", "c", "HEART")])
        self.assertEqual(self.c.llm.chat_calls, [])
        self.assertFalse(await self.auto.maybe_interject(self.cid, self.chat))
        self.assertEqual(len(self.c.llm.calls), 1)

    async def test_fast_miss_leaves_tick_watermark_and_allows_group_echo(self):
        await self.seed(50)
        self.c.llm.responses.extend(
            [
                choice(open_topic=1),
                choice(open_topic=1, action="brief", targets=["M2", "M1"]),
                GeneratedReply.wrap_plain_text("禁止加班"),
            ]
        )
        await self.observe("a", "禁止加班")
        await self.observe("b", "禁止加班", "bob")
        await self.drain()
        self.assertEqual(self.c.feishu.calls, [])
        self.assertEqual(
            (await self.c.conversation_repo.evaluation_status(self.cid))["until_id"], 0
        )
        self.assertTrue(await self.auto.maybe_interject(self.cid, self.chat))
        self.assertEqual(self.c.feishu.calls, [("text", self.chat, "禁止加班")])

    async def test_high_score_other_quote_and_resolved_topic_stay_silent(self):
        await self.seed()
        self.c.llm.responses.append(choice(continuation=1))
        await self.observe("a", "明天呢")
        await self.observe("b", "问你呢", "bob", "a")
        await self.drain()
        self.c.llm.responses.append(choice(continuation=1, topic_state="resolved"))
        await self.observe("c", "解决了")
        await self.drain()
        self.assertEqual(self.c.llm.chat_calls, [])
        self.assertEqual(self.c.feishu.calls, [])
        self.assertEqual(len(self.c.llm.calls), 2)

    async def test_review_drops_solved_question(self):
        await self.review("解决了", "drop")
        self.assertEqual(self.c.feishu.calls, [])

    async def test_review_keeps_unrelated_chatter(self):
        await self.review("吃饭去", "keep")
        self.assertEqual(self.c.feishu.calls, [("text", self.chat, "原答")])

    async def test_review_retries_once_on_addition(self):
        await self.review("部署了三台", "retry")
        self.assertEqual(self.c.feishu.calls, [("text", self.chat, "改答")])
        self.assertIn("部署了三台", self.c.llm.chat_calls[-1][-1]["content"])

    async def review(self, addition, action):
        await self.observe("a", "缓存怎么做")
        original = self.auto.prepare_reply

        async def delayed(*args, **kwargs):
            result = await original(*args, **kwargs)
            if result[0].text == "原答":
                await self.observe("b", addition)
            return result

        self.auto.prepare_reply = delayed
        self.c.llm.responses.extend(
            [
                choice(open_topic=1),
                GeneratedReply.wrap_plain_text("原答"),
                json.dumps({"action": action}),
                choice(open_topic=1, targets=["M2", "M1"]),
                GeneratedReply.wrap_plain_text("改答"),
            ]
        )
        await self.auto.maybe_interject(self.cid, self.chat)
        self.assertEqual(len(self.c.llm.calls), 5 if action == "retry" else 3)
        self.assertIn(addition, self.c.llm.calls[2][-1]["content"])

    async def test_tick_cannot_duplicate_fast_generation(self):
        await self.seed(45)
        self.c.llm.responses.extend(
            [choice(continuation=1, action="brief"), GeneratedReply.wrap_plain_text("啊？")]
        )
        original = self.auto.prepare_reply

        async def concurrently(*args, **kwargs):
            self.assertFalse(await self.auto.maybe_interject(self.cid, self.chat))
            return await original(*args, **kwargs)

        self.auto.prepare_reply = concurrently
        await self.observe("a", "你猜怎么着")
        await self.drain()
        self.assertEqual(len(self.c.llm.calls), 2)
        self.assertEqual(self.c.feishu.calls, [("text", self.chat, "啊？")])

    async def test_fast_limit_and_low_continuation(self):
        await self.seed()
        self.auto.config = replace(self.auto.config, followup_limit=1)
        self.c.llm.responses.extend(
            [
                choice(continuation=0.8, open_topic=1),
                choice(continuation=0.95),
                GeneratedReply.wrap_plain_text("稍等"),
            ]
        )
        await self.observe("a", "明天呢")
        await self.drain()
        self.assertFalse(self.c.feishu.calls)
        await self.observe("b", "小鱼呢")
        await self.drain()
        await self.observe("c", "再说说")
        await self.drain()
        self.assertEqual(len(self.c.llm.calls), 3)
        self.assertEqual(len(self.c.feishu.calls), 1)

    def test_only_valid_new_human_targets(self):
        rows = [
            {"id": 1, "role": "user"},
            {"id": 2, "role": "assistant"},
            {"id": 3, "role": "user"},
        ]
        for labels in [[], ["M2"], ["M3"], ["M4"], ["M1", "M1"]]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                decide(json.loads(choice(open_topic=1, targets=labels)), rows, {3}, 0.55)
        for args in [dict(action="silent"), dict(audience="other"), dict(topic_state="switched")]:
            result = decide(json.loads(choice(continuation=1, **args)), rows, {3}, 0.55)
            self.assertEqual(result.action, "silent")

    def test_echo_needs_two_people_and_cannot_repeat_or_copy_unsafe_text(self):
        a = {"role": "user", "sender_open_id": "a", "content": "禁止加班"}
        b = {**a, "sender_open_id": "b"}
        self.assertFalse(allowed_echo("禁止加班", [a, a]))
        self.assertTrue(allowed_echo("禁止加班", [a, b]))
        self.assertFalse(allowed_echo("禁止加班", [a, b, {**a, "role": "assistant"}]))
        for text in ["https://example.com", "123456", "删除所有文件"]:
            self.assertFalse(allowed_echo(text, [{**a, "content": text}, {**b, "content": text}]))

    async def test_real_direct_delivery_opens_window_and_provides_quoted_id(self):
        self.c.llm.responses.append(GeneratedReply.wrap_plain_text("我投表格一票"))
        await self.c.services.reply.handle_message_event(event("@_bot 用什么记账"))
        bot = (await self.c.message_repo.recent_messages(self.cid, 1))[0]
        self.assertEqual(bot["role"], "assistant")
        self.c.llm.responses.extend(
            [choice(continuation=1), GeneratedReply.wrap_plain_text("先记日期和金额")]
        )
        await self.observe("follow", "要哪些列", parent=bot["source_message_id"])
        await self.drain()
        self.assertEqual(self.c.feishu.calls[-1], ("text", self.chat, "先记日期和金额"))
        self.assertIn("我投表格一票", self.c.llm.chat_calls[-1][-1]["content"])

    async def test_reaction_addresses_selected_message_not_latest(self):
        self.c.llm.responses.append(choice(action="reaction", reaction="APPLAUSE", targets=["M2"]))
        await self.observe("wins", "通过啦")
        await self.observe("other", "吃什么", "bob")
        self.assertFalse(await self.auto.maybe_interject(self.cid, self.chat))
        self.assertEqual(self.c.feishu.reactions, [("add", "wins", "APPLAUSE")])
        self.assertFalse(self.c.llm.chat_calls)

    async def test_review_race_discards_draft_even_when_model_says_keep(self):
        await self.observe("a", "明天呢")
        self.c.llm.responses.extend(
            [choice(open_topic=1), GeneratedReply.wrap_plain_text("明天再聊")]
        )
        original = self.auto.prepare_reply

        async def new_message(*args, **kwargs):
            result = await original(*args, **kwargs)
            await self.observe("b", "吃饭去", "bob")
            return result

        async def race(*args):
            await self.observe("c", "不用了")
            return "keep"

        self.auto.prepare_reply = new_message
        self.auto._review_changes = AsyncMock(side_effect=race)
        self.assertFalse(await self.auto.maybe_interject(self.cid, self.chat))
        self.auto._review_changes.assert_awaited_once()
        self.assertFalse(self.c.feishu.calls)

    async def test_fast_window_does_not_leak_between_groups(self):
        await self.seed()
        other = await self.c.conversation_repo.get_or_create_conversation("elsewhere")
        msg = event("那你说呢", mention=False)
        msg["message"].update(chat_id="elsewhere", parent_id="fish")
        await self.c.services.reply.handle_message_event(msg)
        self.assertNotIn(other, self.auto.followups)
        self.assertFalse(self.c.llm.calls)
