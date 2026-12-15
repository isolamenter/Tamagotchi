from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from dafeiyu.domain.consolidation import validate_result
from dafeiyu.domain.conversation import ConversationContext
from dafeiyu.domain.memory import MemoryDomain
from dafeiyu.integrations.llm_client import LLMClient, _to_responses_input
from tests.helpers import container, event, make_config


class RoleplayImprovementTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = container(str(Path(self.tmp.name) / "roleplay.db"))
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat-fixture")

    async def asyncTearDown(self):
        await self.c.runtime.close()
        self.tmp.cleanup()

    def test_chat_uses_compact_visual_summary_while_full_spec_stays_available(self):
        config = make_config()
        self.assertIn("蓝白女仆裙", config.persona_style_prompt)
        self.assertIn("服装是角色识别锚点", config.persona_style_prompt)
        self.assertNotIn("2.8 头身", config.persona_style_prompt)
        self.assertIn("2.8 头身", config.persona_visual_prompt)

    def test_responses_input_keeps_static_prefix_and_tail_guidance_after_history(self):
        messages = [
            {"role": "system", "content": "static persona"},
            {"role": "user", "content": "old turn"},
            {"role": "assistant", "content": "old reply"},
            {"role": "system", "content": "tail guidance"},
            {"role": "user", "content": "current turn"},
        ]
        instructions, input_items = _to_responses_input(messages)
        self.assertEqual(instructions, "static persona")
        self.assertEqual(
            input_items,
            [
                {"role": "user", "content": "old turn"},
                {"role": "assistant", "content": "old reply"},
                {"role": "developer", "content": "tail guidance"},
                {"role": "user", "content": "current turn"},
            ],
        )

    async def test_openai_responses_strips_internal_message_keys(self):
        seen = {}

        class Responses:
            async def create(self, **kwargs):
                seen.update(kwargs)
                from types import SimpleNamespace

                return SimpleNamespace(
                    id="resp_1",
                    status="completed",
                    output_text='{"ok": true}',
                    output=[],
                    usage=None,
                )

        from types import SimpleNamespace

        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = replace(make_config(), model_name="fixture-chat")
        llm.client = SimpleNamespace(responses=Responses())
        await llm.chat_json(
            [{"role": "system", "content": "tail", "_internal": True}],
            max_tokens=64,
            temperature=0.5,
        )
        self.assertEqual(seen["input"], [{"role": "developer", "content": "tail"}])

    def test_stale_relative_memory_when_is_recomputed_from_timestamp(self):
        now = datetime(2026, 12, 1, 8, 0, tzinfo=UTC).timestamp()
        five_days_ago = now - 5 * 86400
        domain = MemoryDomain(make_config())
        block = domain.render_recall_block(
            [
                {
                    "id": 1,
                    "kind": "reality",
                    "origin": "compression",
                    "when": "刚才",
                    "who": "群里",
                    "what": "大家讨论了火锅",
                    "vibe": "热闹",
                    "created_at": five_days_ago,
                }
            ],
            {},
            now=now,
        )
        self.assertIn("5天前", block)
        self.assertNotIn("｜刚才｜", block)
        self.assertIn("群聊共同记忆", block)

    def test_history_inserts_time_marker_across_long_gaps(self):
        ctx = ConversationContext(make_config())
        t0 = datetime(2026, 11, 30, 10, 0, tzinfo=UTC).timestamp()
        t1 = t0 + 7200
        messages = ctx.base_messages(
            "sys",
            [
                {"role": "user", "content": "早安", "ts": t0},
                {"role": "user", "content": "中午了", "ts": t1},
            ],
            {},
        )
        self.assertNotIn("【时间：", messages[1]["content"])
        self.assertIn("【时间：", messages[2]["content"])

    async def test_p2p_chat_uses_private_wrapping_and_notice(self):
        p2p_cid = await self.c.conversation_repo.get_or_create_conversation("p2p-chat")
        ev = event("你好呀", chat_type="p2p", mention=False)
        ev["message"]["chat_id"] = "p2p-chat"
        await self.c.services.reply.handle_message_event(ev)
        sent = self.c.llm.chat_calls[-1]
        full = "\n".join(m["content"] for m in sent)
        self.assertIn("一对一私聊", full)
        self.assertIn("[私聊]", sent[-1]["content"])
        self.assertNotIn("群友（名字未知）", sent[-1]["content"])
        self.assertEqual(await self.c.system_repo.get_sys_cache(f"chat_type:{p2p_cid}"), "p2p")

    async def test_quoted_parent_message_is_injected_without_polluting_evidence(self):
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "周末打算去吃寿喜烧",
            sender_name="阿青",
            sender_open_id="bob",
            source_message_id="parent-msg-1",
        )
        ev = event("@_bot 这个靠谱吗？", message_id="child-msg-1")
        ev["message"]["parent_id"] = "parent-msg-1"
        await self.c.services.reply.handle_message_event(ev)
        user_turn = self.c.llm.chat_calls[-1][-1]["content"]
        self.assertIn("【引用 阿青 之前的消息：周末打算去吃寿喜烧】", user_turn)
        rows = await self.c.message_repo.recent_messages(self.cid, 10)
        child = next(r for r in rows if r["source_message_id"] == "child-msg-1")
        self.assertEqual(child["evidence_text"], "这个靠谱吗？")

    async def test_reply_to_bot_message_uses_persisted_feishu_id(self):
        await self.c.services.reply.handle_message_event(event("@_bot 你好", message_id="first"))
        rows = await self.c.message_repo.recent_messages(self.cid, 10)
        bot = next(row for row in rows if row["role"] == "assistant")
        self.assertTrue(bot["source_message_id"])
        followup = event("@_bot 能再解释一下吗", message_id="followup")
        followup["message"]["parent_id"] = bot["source_message_id"]
        await self.c.services.reply.handle_message_event(followup)
        self.assertIn(
            f"【引用 {self.c.config.character_name} 之前的消息：",
            self.c.llm.chat_calls[-1][-1]["content"],
        )

    async def test_sticker_uses_dedicated_fallback_reply(self):
        await self.c.services.reply.handle_message_event(
            event({"file_key": "st"}, message_type="sticker", message_id="sticker-1")
        )
        self.assertEqual(self.c.feishu.calls[-1][-1], self.c.config.fallback_replies["sticker"])

    async def test_batch_reply_omits_meme_catalog_prompt(self):
        self.c.services.reply.config = replace(self.c.config, reply_debounce_sec=0.01)
        await asyncio.gather(
            self.c.services.reply.handle_message_event(event("@_bot 第一条", message_id="b1")),
            self.c.services.reply.handle_message_event(event("@_bot 第二条", message_id="b2")),
        )
        system = "\n".join(m["content"] for m in self.c.llm.chat_calls[-1] if m["role"] == "system")
        self.assertNotIn("【可选梗图场景目录】", system)

    async def test_rolling_style_window_excludes_multiple_recent_turns(self):
        self.c.runtime.record_style_ids(self.cid, {"id-a"})
        self.c.runtime.record_style_ids(self.cid, {"id-b"})
        self.assertEqual(self.c.runtime.recent_style_ids(self.cid), {"id-a", "id-b"})

    async def test_compression_keeps_direct_dialogue_as_reality_and_downgrades_diary(self):
        self.c.services.memory.config = replace(self.c.config, buffer_keep=1)
        m1 = await self.c.message_repo.append_message(
            self.cid, "user", "我喜欢热腾腾的拉面", sender_open_id="alice", source="direct"
        )
        m2 = await self.c.message_repo.append_message(
            self.cid, "assistant", "热拉面配溏心蛋最棒啦", source="direct"
        )
        m3 = await self.c.message_repo.append_message(
            self.cid, "assistant", "今天的日记碎碎念", source="diary"
        )
        await self.c.message_repo.append_message(self.cid, "user", "保留的一条")
        self.c.llm.responses.append(
            json.dumps(
                {
                    "cards": [
                        {
                            "kind": "reality",
                            "when": "刚才",
                            "who": "群友",
                            "what": "聊了热拉面",
                            "vibe": "开心",
                            "hooks": "拉面",
                            "source_ids": [m1, m2],
                        },
                        {
                            "kind": "reality",
                            "when": "刚才",
                            "who": "大肥鱼",
                            "what": "日记里的感想",
                            "vibe": "平静",
                            "hooks": "日记",
                            "source_ids": [m3],
                        },
                    ]
                }
            )
        )
        await self.c.services.memory.compress_conversation_memory(self.cid)
        cards = {c["what"]: c for c in await self.c.memory_repo.recent_cards(self.cid, 10)}
        self.assertEqual(cards["聊了热拉面"]["kind"], "reality")
        self.assertEqual(cards["日记里的感想"]["kind"], "hearsay")

    async def test_memory_recall_filters_below_similarity_threshold(self):
        inserted = await self.c.memory_repo.save_compressed_cards(
            self.cid,
            [{"what": "高相关", "kind": "reality"}, {"what": "低相关", "kind": "reality"}],
            new_until_id=1,
        )
        await self.c.memory_repo.store_embedding(inserted[0][0], "高相关", [1.0, 0.0])
        await self.c.memory_repo.store_embedding(inserted[1][0], "低相关", [0.1, 0.995])
        scored = await self.c.memory_repo.score_cards(self.cid, [1.0, 0.0], 5)
        self.assertEqual([c["what"] for c in scored], ["高相关"])

    async def test_proactive_reaction_triggers_without_speaking_and_recall_uses_subjects(self):
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "终于通过上线评审啦！",
            sender_name="小林",
            sender_open_id="alice",
            is_observer=True,
            source="observer",
            source_message_id="obs-msg-1",
        )
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        self.c.llm.responses.append(
            json.dumps(
                {
                    "should_speak": False,
                    "reason": "点个掌声庆祝就够了",
                    "topic": "上线评审通过",
                    "reaction": "APPLAUSE",
                }
            )
        )
        decision = await self.c.services.autonomous.evaluate_proactive_speaking(self.cid, state)
        await asyncio.gather(*list(self.c.runtime.background_tasks))
        self.assertIsNone(decision)
        self.assertIn(("add", "obs-msg-1", "APPLAUSE"), self.c.feishu.reactions)
        self.assertIn("当前时间：", self.c.llm.calls[-1][-1]["content"])

    async def test_proactive_speak_uses_recent_chat_and_active_subjects_without_meme_catalog(self):
        with self.c.db.connect() as conn:
            conn.execute(
                "INSERT INTO memories(conversation_id,kind,what,who,created_at,subject_ids,reporter_ids,evidence,origin,profile_key,profile_category,confidence) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    self.cid,
                    "reality",
                    "ALICE_LOVES_MATCHA",
                    "小林",
                    time.time(),
                    json.dumps(["alice"]),
                    json.dumps(["alice"]),
                    "[]",
                    "daily",
                    "饮品偏好",
                    "preference",
                    "confirmed",
                ),
            )
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "下午好想喝点抹茶呀",
            sender_name="小林",
            sender_open_id="alice",
            is_observer=True,
            source="observer",
        )
        self.c.llm.responses.append('{"reply_mode":"normal","reply":"抹茶我也喜欢"}')
        await self.c.services.autonomous.proactive_speak(
            self.cid, "chat-fixture", "群友聊到抹茶", "抹茶"
        )
        system = "\n".join(m["content"] for m in self.c.llm.calls[-1] if m["role"] == "system")
        self.assertIn("ALICE_LOVES_MATCHA", system)
        self.assertNotIn("【可选梗图场景目录】", system)

    async def test_dream_uses_recent_topics_avoids_prev_dream_and_includes_visual_spec(self):
        now = datetime(2026, 10, 29, 2, tzinfo=UTC).timestamp()
        await self.c.message_repo.append_message(
            self.cid, "assistant", "昨晚梦到在云朵上烤红薯", source="dream", ts=now - 86400
        )
        await self.c.message_repo.append_message(
            self.cid,
            "user",
            "最近迷上了拼乐高船",
            sender_open_id="alice",
            source="observer",
            ts=now - 3600,
        )
        self.c.llm.responses.append(
            '{"reply_mode":"normal","reply":"梦到鲸尾当船桨划乐高船啦","image_prompt":"乐高船"}'
        )
        dream = next(e for e in self.c.config.scheduled_events if e["kind"] == "dream")
        with patch("dafeiyu.services.scheduled_service.time.time", return_value=now):
            await self.c.services.scheduled.speak(self.cid, "chat-fixture", dream, "2026-10-29")
        system = "\n".join(m["content"] for m in self.c.llm.calls[-1] if m["role"] == "system")
        self.assertIn("昨晚梦到在云朵上烤红薯", system)
        self.assertIn("2.8 头身", system)
        self.assertNotIn("【可选梗图场景目录】", system)
        self.assertEqual(
            self.c.llm.call_options[-1]["temperature"], self.c.config.dream_temperature
        )

    async def test_consolidation_passes_readonly_assistant_context_and_existing_draft(self):
        now = datetime(2026, 10, 26, 11, tzinfo=UTC).timestamp()
        daily = self.c.services.consolidation
        daily.config = replace(
            self.c.config,
            consolidation={**self.c.config.consolidation, "retry_sec": 0, "max_messages": 1},
        )
        m1 = await self.c.message_repo.append_message(
            self.cid, "user", "今天做了草莓蛋糕", sender_open_id="alice", ts=now - 60
        )
        await self.c.message_repo.append_message(
            self.cid, "assistant", "草莓蛋糕我也想分一小块呀", source="direct", ts=now - 50
        )
        await self.c.message_repo.append_message(
            self.cid, "user", "哈哈好的", sender_open_id="alice", ts=now - 40
        )
        self.c.llm.responses.append(
            json.dumps(
                {
                    "aliases": [],
                    "cards": [],
                    "diary": {
                        "text": "今天听说有草莓蛋糕，馋得不行。",
                        "evidence": [{"message_id": m1, "quote": "草莓蛋糕"}],
                    },
                }
            )
        )
        self.assertTrue(await daily.maybe_consolidate(self.cid, now))
        first_payload = json.loads(self.c.llm.calls[0][-1]["content"])
        self.assertEqual(
            first_payload["assistant_context"][0]["content"], "草莓蛋糕我也想分一小块呀"
        )
        self.assertNotIn("existing_diary_draft", first_payload)

        self.c.llm.responses.append(json.dumps({"aliases": [], "cards": [], "diary": None}))
        self.assertTrue(await daily.maybe_consolidate(self.cid, now + 1))
        second_payload = json.loads(self.c.llm.calls[1][-1]["content"])
        self.assertEqual(second_payload["existing_diary_draft"], "今天听说有草莓蛋糕，馋得不行。")
        # Verify assistant message IDs can never pass validate_result as evidence
        with self.assertRaises(ValueError):
            validate_result(
                json.dumps(
                    {
                        "aliases": [],
                        "cards": [],
                        "diary": {
                            "text": "试图引用机器人发言",
                            "evidence": [{"message_id": 99999, "quote": "草莓蛋糕"}],
                        },
                    }
                ),
                first_payload["events"],
            )

    async def test_large_existing_diary_does_not_block_full_evidence_batch(self):
        now = datetime(2026, 10, 26, 11, tzinfo=UTC).timestamp()
        daily = self.c.services.consolidation
        daily.config = replace(
            self.c.config,
            consolidation={
                **self.c.config.consolidation,
                "retry_sec": 0,
                "max_messages": 1,
                "max_context_chars": 12000,
            },
        )
        first = await self.c.message_repo.append_message(
            self.cid, "user", "今天有蛋糕", sender_open_id="alice", ts=now - 60
        )
        await self.c.message_repo.append_message(
            self.cid, "user", "新话题" * 10000, sender_open_id="alice", ts=now - 50
        )
        self.c.llm.responses.append(
            json.dumps(
                {
                    "aliases": [],
                    "cards": [],
                    "diary": {
                        "text": '"' * 1200,
                        "evidence": [{"message_id": first, "quote": "蛋糕"}],
                    },
                }
            )
        )
        self.assertTrue(await daily.maybe_consolidate(self.cid, now))
        self.c.llm.responses.append(json.dumps({"aliases": [], "cards": [], "diary": None}))
        self.assertTrue(await daily.maybe_consolidate(self.cid, now + 1))
        request = self.c.llm.calls[-1]
        self.assertLessEqual(sum(len(m["content"]) for m in request), 12000)
        self.assertNotIn("existing_diary_draft", json.loads(request[-1]["content"]))


if __name__ == "__main__":
    unittest.main()
