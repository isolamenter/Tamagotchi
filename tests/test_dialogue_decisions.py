from __future__ import annotations

import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

from tests.helpers import container, dialogue_decision, event, participation_eval


class DialogueDecisionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = container(str(Path(self.tmp.name) / "decision.db"))
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat-fixture")
        self.reply = self.c.services.reply
        self.auto = self.c.services.autonomous
        self.auto.scheduled.maybe_publish = AsyncMock(return_value=(False, False))

    async def asyncTearDown(self):
        await self.c.runtime.close()
        self.tmp.cleanup()

    async def test_query_rewrite_and_intent_guidance_without_second_pre_reply_decision(self):
        item = await self.c.services.incoming.parse(event("@_bot 我终于弄完了"))
        self.c.llm.decision_responses.append(
            dialogue_decision(
                ["alice"], intent="emotional_support", mode="reaction", query="游戏项目完成"
            )
        )
        recall = AsyncMock(return_value="【项目记忆】")
        self.c.services.memory.build_recall_block = recall
        await self.reply.generate(self.cid, [item], set())
        self.assertEqual([x.get("decision", False) for x in self.c.llm.call_options], [True, False])
        self.assertEqual(recall.call_args.kwargs["query"], "游戏项目完成")
        self.assertEqual(recall.call_args.kwargs["subject_ids"], {"alice"})
        system = "\n".join(m["content"] for m in self.c.llm.chat_calls[0] if m["role"] == "system")
        self.assertIn("先共情安慰", system)
        self.assertIn("建议回复模式 reaction", system)
        self.assertIn("【项目记忆】", system)
        self.assertNotIn("【可选梗图场景目录】", system)

    async def test_long_reply_example_matches_mode_and_intent(self):
        examples = self.c.config.style_corpus["long_reply"]
        intents = ("knowledge", "problem_solving", "emotional_support")
        item = await self.c.services.incoming.parse(event("@_bot 多讲讲"))
        for intent, mode in (
            ("knowledge", "normal"),
            ("emotional_support", "reaction"),
            ("casual", "substantive"),
            *((name, "substantive") for name in intents),
        ):
            with self.subTest(intent=intent, mode=mode):
                self.c.llm.decision_responses.append(
                    dialogue_decision(["alice"], intent=intent, mode=mode)
                )
                await self.reply.generate(self.cid, [item], set())
                system = "\n".join(
                    m["content"] for m in self.c.llm.chat_calls[-1] if m["role"] == "system"
                )
                selected = [intent] if mode == "substantive" and intent in intents else []
                self.assertEqual(system.count(examples["header"]), len(selected))
                if selected:
                    request = self.c.llm.chat_calls[-1]
                    self.assertEqual(request[-2]["role"], "user")
                    self.assertTrue(request[-1]["content"].startswith(examples["header"]))
                self.assertEqual(
                    [name for name in intents if examples[name].strip() in system], selected
                )

    async def test_invalid_decision_preserves_raw_query_and_explicit_subject(self):
        item = await self.c.services.incoming.parse(event("@_bot 那个怎么样"))
        self.c.llm.decision_responses.append(
            dialogue_decision(["foreign"], intent="memory_recall", query="伪造检索条件")
        )
        recall = AsyncMock(return_value="")
        self.c.services.memory.build_recall_block = recall
        await self.reply.generate(self.cid, [item], set())
        self.assertEqual(recall.call_args.kwargs["query"], item.text)
        self.assertEqual(recall.call_args.kwargs["subject_ids"], {"alice"})
        tail_system = "\n".join(
            m["content"] for m in self.c.llm.chat_calls[0][1:] if m["role"] == "system"
        )
        self.assertIn("人物路由暂不可用", tail_system)
        self.assertNotIn("人物路由暂不可用", self.c.llm.chat_calls[0][0]["content"])

    async def test_jit_recall_skips_embedding_when_need_memory_is_false(self):
        item = await self.c.services.incoming.parse(event("@_bot 早安呀"))
        self.c.llm.decision_responses.append(
            dialogue_decision([], intent="casual", mode="reaction", need_memory=False)
        )
        embed = AsyncMock(return_value=[[1.0, 0.0, 0.0]])
        self.c.llm.embed_texts = embed
        await self.reply.generate(self.cid, [item], set())
        self.assertEqual(embed.await_count, 0)
        self.assertEqual(
            self.c.llm.call_options[-1].get("prompt_cache_key"),
            f"dafeiyu:reply:{self.cid}",
        )

    async def test_need_web_search_gates_reply_search_tool(self):
        item = await self.c.services.incoming.parse(event("@_bot 今天北京天气怎么样"))
        self.c.llm.decision_responses.append(
            dialogue_decision(
                ["alice"],
                intent="knowledge",
                mode="normal",
                need_memory=False,
                need_web_search=True,
            )
        )
        await self.reply.generate(self.cid, [item], set())
        self.assertTrue(self.c.llm.call_options[-1]["web_search"])
        self.assertIn(self.c.config.web_search_prompt, self.c.llm.chat_calls[-1][0]["content"])

        casual = await self.c.services.incoming.parse(event("@_bot 早安"))
        self.c.llm.decision_responses.append(
            dialogue_decision(
                ["alice"],
                intent="casual",
                mode="reaction",
                need_memory=False,
                need_web_search=False,
            )
        )
        await self.reply.generate(self.cid, [casual], set())
        self.assertFalse(self.c.llm.call_options[-1]["web_search"])
        self.assertNotIn(self.c.config.web_search_prompt, self.c.llm.chat_calls[-1][0]["content"])

    async def set_pending_topic(self, age_sec=60):
        now = time.time()
        await self.c.conversation_repo.mutate_state(
            self.cid,
            lambda s: {
                **s,
                "last_proactive_topic": "午饭吃什么",
                "last_proactive_ts": now - age_sec,
                "last_proactive_answered": False,
            },
        )

    async def test_direct_unrelated_reply_does_not_mark_topic_answered(self):
        await self.set_pending_topic()
        self.c.llm.decision_responses.append(dialogue_decision(["alice"], intent="knowledge"))
        await self.reply.handle_message_event(event("@_bot Python 怎么用"))
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        self.assertFalse(state["last_proactive_answered"])
        self.c.llm.decision_responses.append(dialogue_decision(["alice"], answered=True))
        await self.reply.handle_message_event(event("@_bot 午饭吃寿喜烧吧", message_id="second"))
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        self.assertTrue(state["last_proactive_answered"])

    async def test_soft_cooldown_blocks_low_score_but_updates_answered_and_allows_high_continuation(
        self,
    ):
        await self.set_pending_topic(age_sec=60)
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "午饭吃寿喜烧吧",
            sender_open_id="alice",
            is_observer=True,
            source="observer",
            source_message_id="observer-1",
        )
        # Score 0.65 is below soft-cooldown threshold (~0.84 at 60s/1800s), so it does not speak
        # yet still marks the proactive topic as answered and skips embedding during eval.
        embed = AsyncMock(return_value=[[1.0, 0.0, 0.0]])
        self.c.llm.embed_texts = embed
        self.c.llm.responses.append(
            participation_eval(
                open_topic=0.65,
                reason="回答鱼的问题",
                topic="午饭",
                answered=True,
            )
        )
        result = await self.auto.maybe_interject(self.cid, "chat-fixture")
        self.assertFalse(result)
        self.assertEqual(embed.await_count, 0)
        self.assertTrue(
            (await self.c.conversation_repo.load_conversation_state(self.cid))[
                "last_proactive_answered"
            ]
        )
        self.assertEqual(self.c.feishu.calls, [])
        self.assertIn("[新消息]", self.c.llm.calls[-1][-1]["content"])
        self.assertEqual(len(self.c.llm.calls), 1)

    async def test_timing_debounce_and_mood(self):
        item = await self.c.services.incoming.parse(event("@_bot 你好"))
        self.reply.config = replace(self.c.config, reply_debounce_sec=1.5)
        self.assertEqual(self.reply._debounce([item]), 0.5)
        self.assertEqual(self.reply._debounce([item, item]), 1.5)
        self.assertEqual(self.reply._debounce([replace(item, text="还有一个问题")]), 1.5)
        self.reply.config = self.c.config
        for age, expected in [(1, "延续"), (310, "淡下来"), (1801, "不要沿用")]:
            self.assertIn(
                expected,
                self.reply.context.mood_notice([{"role": "assistant", "ts": time.time() - age}]),
            )
        self.c.llm.responses.append('{"reply_mode":"normal","reply":"在呢"}')
        with self.assertLogs("dafeiyu", "INFO") as logs:
            await self.reply.handle_message_event(event("@_bot 你好"))
        for stage in ("queue", "decision", "recall", "generation", "delivery", "total"):
            self.assertIn("stage=" + stage + " ms=", " ".join(logs.output))

    async def test_direct_reply_during_generation_invalidates_interjection(self):
        await self.c.message_repo.append_message(
            self.cid, "user", "接着呢", sender_open_id="alice", is_observer=True, source="observer"
        )
        self.c.llm.responses.append(participation_eval(continuation=1, reason="追问", topic="话题"))
        original = self.auto.prepare_reply

        async def interrupted(*args, **kwargs):
            self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
            self.c.llm.responses.append('{"reply_mode":"normal","reply":"先回答你"}')
            await self.reply.handle_message_event(event("@_bot 帮个忙"))
            self.c.llm.responses.append('{"reply_mode":"normal","reply":"过期插话"}')
            return await original(*args, **kwargs)

        self.auto.prepare_reply = interrupted
        self.assertFalse(await self.auto.maybe_interject(self.cid, "chat-fixture"))
        rows = await self.c.message_repo.recent_messages(self.cid, 10)
        self.assertEqual([x["content"] for x in rows if x["role"] == "assistant"], ["先回答你"])

    async def test_high_continuation_speaks_during_soft_cooldown_and_other_directed_attenuates(
        self,
    ):
        self.auto.config = replace(self.auto.config, proactive_min_gap_sec=0.0)
        await self.c.conversation_repo.mutate_state(
            self.cid, lambda s: {**s, "last_reply_ts": time.time() - 5}
        )
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "那接下来呢？",
            sender_open_id="alice",
            is_observer=True,
            source="observer",
            source_message_id="observer-2",
        )
        # continuation=0.92 clears high_threshold=0.85 even right after a reply.
        self.c.llm.responses.extend(
            [
                participation_eval(
                    continuation=0.92,
                    other_directed=0.9,
                    reason="明确追问",
                    topic="继续解释",
                ),
                json.dumps({"reply_mode": "normal", "reply": "接下来是第二步。"}),
            ]
        )
        self.assertTrue(await self.auto.maybe_interject(self.cid, "chat-fixture"))
        self.assertEqual(len(self.c.llm.calls), 2)
        self.assertIn("群友正在延续与你的对话", self.c.llm.chat_calls[0][-2]["content"])
        self.assertEqual(self.c.feishu.calls[-1][0], "text")
        stats = self.c.runtime.stats(self.cid)
        self.assertEqual((stats.evaluated, stats.sent, stats.answered), (1, 1, 0))
        ts = stats.pending_ts
        self.assertIsNotNone(ts)
        stats.record_answer(self.cid, ts - 1)
        self.assertEqual(stats.answered, 0)
        stats.record_answer(self.cid, ts)
        stats.record_answer(self.cid, ts)
        self.assertEqual(stats.answered, 1)

    async def test_unanswered_eval_backoff_reduces_repeated_calls(self):
        now = time.time()
        await self.set_pending_topic(age_sec=60)
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "水群一句",
            sender_open_id="alice",
            is_observer=True,
            source="observer",
            ts=now,
        )
        self.c.llm.responses.append(participation_eval(open_topic=0.1, reason="水群", topic="水群"))
        self.assertFalse(await self.auto.maybe_interject(self.cid, "chat-fixture"))
        self.assertEqual(len(self.c.llm.calls), 1)
        # Another message 120s later: still within unanswered_eval_backoff_sec (300s) -> skipped.
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "又水一句",
            sender_open_id="bob",
            is_observer=True,
            source="observer",
            ts=now + 120,
        )
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        status = await self.c.conversation_repo.evaluation_status(self.cid)
        self.assertEqual(self.auto.eval_interval_sec(state, status), 300.0)

    async def test_invalid_flags_do_not_mark_topic_or_send(self):
        await self.set_pending_topic(age_sec=60)
        await self.c.message_repo.append_message(
            self.cid, "user", "无关消息", is_observer=True, source="observer"
        )
        self.c.llm.responses.append(
            json.dumps(
                {
                    "continuation": 0.9,
                    "bot_relevance": 0.0,
                    "open_topic": 0.0,
                    "other_directed": 0.0,
                    "reason": "回复",
                    "topic": "无关",
                    "reaction": "",
                    "proactive_answered": "true",
                }
            )
        )
        self.assertFalse(await self.auto.maybe_interject(self.cid, "chat-fixture"))
        self.assertFalse(
            (await self.c.conversation_repo.load_conversation_state(self.cid))[
                "last_proactive_answered"
            ]
        )
        self.assertEqual(self.c.feishu.calls, [])
