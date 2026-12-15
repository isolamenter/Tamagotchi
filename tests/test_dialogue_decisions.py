from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

from tests.helpers import container, dialogue_decision, event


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

    async def set_pending_topic(self):
        now = time.time()
        await self.c.conversation_repo.mutate_state(
            self.cid,
            lambda s: {
                **s,
                "last_proactive_topic": "午饭吃什么",
                "last_proactive_ts": now - 10,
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

    async def test_observer_acknowledgement_during_cooldown_updates_state_without_speaking(self):
        await self.set_pending_topic()
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "午饭吃寿喜烧吧",
            sender_open_id="alice",
            is_observer=True,
            source="observer",
            source_message_id="observer-1",
        )
        self.c.llm.responses.append(
            json.dumps(
                {
                    "should_speak": True,
                    "reason": "回答鱼的问题",
                    "topic": "午饭",
                    "continuation": True,
                    "proactive_answered": True,
                }
            )
        )
        result = await self.auto.maybe_interject(self.cid, "chat-fixture")
        self.assertFalse(result)
        self.assertTrue(
            (await self.c.conversation_repo.load_conversation_state(self.cid))[
                "last_proactive_answered"
            ]
        )
        self.assertEqual(self.c.feishu.calls, [])
        self.assertIn("[新消息]", self.c.llm.calls[-1][-1]["content"])
        self.assertEqual(len(self.c.llm.calls), 1)

    async def test_observer_followup_rechecks_at_normal_cooldown_boundary(self):
        self.auto.config = replace(self.auto.config, proactive_reply_cooldown_sec=0.05)
        await self.c.conversation_repo.mutate_state(
            self.cid, lambda s: {**s, "last_reply_ts": time.time()}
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
        self.c.llm.responses.extend(
            [
                json.dumps(
                    {
                        "should_speak": True,
                        "reason": "明确追问",
                        "topic": "继续解释",
                        "continuation": True,
                        "proactive_answered": False,
                    }
                ),
                json.dumps({"reply_mode": "normal", "reply": "接下来是第二步。"}),
            ]
        )
        await asyncio.wait_for(self.reply.maybe_event_interject(self.cid, "chat-fixture"), 1)
        self.assertEqual(len(self.c.llm.calls), 2)
        self.assertIn("群友正在延续与你的对话", self.c.llm.chat_calls[0][-2]["content"])
        self.assertEqual(self.c.feishu.calls[-1][0], "text")

    async def test_invalid_flags_do_not_mark_topic_or_send(self):
        await self.set_pending_topic()
        await self.c.message_repo.append_message(
            self.cid, "user", "无关消息", is_observer=True, source="observer"
        )
        self.c.llm.responses.append(
            json.dumps(
                {
                    "should_speak": True,
                    "reason": "回复",
                    "topic": "无关",
                    "continuation": True,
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
