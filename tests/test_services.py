from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dafeiyu.domain.reply import ConversationDecision, GeneratedReply
from dafeiyu.integrations.llm_client import LLMClient
from dafeiyu.services.feishu_events import JOINED, _group_event
from tests.helpers import container, dialogue_decision, event, meme_selection, participation_eval


class ReplyContractTests(unittest.TestCase):
    def test_valid_contract(self):
        reply = GeneratedReply.parse('{"reply_mode":"reaction","reply":"确实","meme_tag":"smug"}')
        self.assertEqual(reply.text, "确实")
        self.assertEqual(reply.mode, "reaction")

    def test_old_double_encoded_or_malformed_contract_is_rejected(self):
        for value in [
            '{"reply":"hello"}',
            '"{\\"reply\\":\\"hello\\"}"',
            '{"reply_mode":"normal","reply":""}',
            "not json",
        ]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                GeneratedReply.parse(value)


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = container(str(Path(self.tmp.name) / "new.db"))
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat-fixture")

    async def asyncTearDown(self):
        await self.c.runtime.close()
        self.tmp.cleanup()

    async def test_p2p_message_is_ignored(self):
        message = await self.c.services.incoming.parse(
            event("你好", chat_type="p2p", mention=False)
        )
        self.assertIsNone(message)
        self.assertFalse(self.c.feishu.calls)

    async def test_bot_address_is_not_chat_content(self):
        message = await self.c.services.incoming.parse(event("@_bot 帮我看报错"))
        self.assertEqual(message.text, "帮我看报错")
        self.assertTrue(message.direct)

    async def test_unknown_bot_identity_stays_observer(self):
        self.c.feishu.fail = "identity"
        message = await self.c.services.incoming.parse(event("@_bot 你好"))
        self.assertFalse(message.direct)

    async def test_other_mentions_and_real_teasing_are_preserved(self):
        data = event("@_bot 你又胖了 @_other")
        data["message"]["mentions"].append(
            {"key": "@_other", "name": "小明", "id": {"open_id": "other"}}
        )
        message = await self.c.services.incoming.parse(data)
        self.assertEqual(message.text, "你又胖了 @小明")

    async def test_image_caption_and_failure_placeholder(self):
        message = await self.c.services.incoming.parse(
            event({"image_key": "key"}, message_type="image")
        )
        self.assertIn("蓝色的玩具", message.text)
        self.c.feishu.fail = "download"
        message = await self.c.services.incoming.parse(
            event({"image_key": "key"}, message_type="image")
        )
        self.assertIn("没看清", message.text)

    async def test_post_extracts_text_image_and_human_mention(self):
        data = {
            "title": "看看",
            "content": [
                [
                    {"tag": "at", "user_id": "bot-id", "user_name": "大肥鱼"},
                    {"tag": "text", "text": "这张图"},
                    {"tag": "img", "image_key": "key"},
                    {"tag": "at", "user_id": "other", "user_name": "小明"},
                ]
            ],
        }
        message = await self.c.services.incoming.parse(event(data, message_type="post"))
        self.assertNotIn("@大肥鱼", message.text)
        self.assertIn("@小明", message.text)
        self.assertIn("蓝色的玩具", message.text)

    async def test_observer_flush_keeps_source_and_human_identity(self):
        await self.c.services.reply.handle_message_event(event("随便聊聊", mention=False))
        await self.c.services.observer.flush_all()
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["is_observer"])
        self.assertEqual(rows[0]["source"], "observer")

    async def test_direct_reply_is_persisted_after_delivery(self):
        await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(
            [(r["role"], r["content"]) for r in rows],
            [("user", "你好"), ("assistant", "在呢")],
        )
        self.assertEqual(self.c.feishu.calls[-1][0], "reply")

    async def test_direct_reply_enables_search_according_to_config(self):
        for enabled in (True, False):
            with self.subTest(web_search_enabled=enabled):
                self.c.services.reply.config = replace(self.c.config, web_search_enabled=enabled)
                self.c.llm.decision_responses.append(
                    dialogue_decision(["alice"], intent="knowledge", need_web_search=True)
                )
                with patch.object(
                    self.c.llm, "chat_json", AsyncMock(wraps=self.c.llm.chat_json)
                ) as chat:
                    await self.c.services.reply.handle_message_event(event("@_bot 今天的天气如何", message_id=f"search-{enabled}"))
                    await asyncio.gather(*self.c.runtime.background_tasks)
                    self.assertEqual(chat.await_count, 3)
                    generation = next(
                        call for call in chat.call_args_list if not call.kwargs.get("decision")
                    )
                    self.assertEqual(generation.kwargs["web_search"], enabled)
                    static_system = generation.args[0][0]["content"]
                    self.assertEqual(self.c.config.web_search_prompt in static_system, enabled)

    async def test_concurrent_messages_are_not_duplicated_or_attributed_to_last_user(
        self,
    ):
        self.c.services.reply.config = replace(self.c.config, reply_debounce_sec=0.01)
        await asyncio.gather(
            self.c.services.reply.handle_message_event(event("@_bot 第一段", sender="alice")),
            self.c.services.reply.handle_message_event(
                event("@_bot 第二段", sender="bob", message_id="message-2")
            ),
        )
        request = self.c.llm.chat_calls[0]
        users = [m["content"] for m in request if m["role"] == "user"]
        self.assertEqual(sum("第一段" in m for m in users), 1)
        self.assertEqual(sum("第二段" in m for m in users), 1)
        self.assertCountEqual([m.split("【", 1)[1].split("】", 1)[0] for m in users], ["P1", "P2"])
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(
            {r["content"]: r["sender_open_id"] for r in rows if r["role"] == "user"},
            {"第一段": "alice", "第二段": "bob"},
        )
        self.assertEqual(sum(r["role"] == "assistant" for r in rows), 1)

    async def test_malformed_model_output_never_leaks_to_chat(self):
        self.c.llm.responses.append("internal malformed json")
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        logs = "\n".join(captured.output)
        self.assertIn("JSONDecodeError", logs)
        self.assertIn("Expecting value", logs)
        self.assertIn("line=1 column=1 position=0 chars=23", logs)
        self.assertNotIn("internal malformed json", logs)
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertNotIn("internal", rows[-1]["content"])

    async def test_invalid_reply_contract_logs_reason_without_leaking_to_chat(self):
        self.c.llm.responses.append('{"reply_mode":"normal"}')
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        logs = "\n".join(captured.output)
        self.assertIn("error=ValueError", logs)
        self.assertNotIn("Invalid reply contract", logs)
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(rows[-1]["content"], self.c.config.fallback_replies["empty_llm"])

    async def test_openai_search_clean_prose_delivers_answer(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = replace(self.c.config, model_name="gpt-6-luna", web_search_enabled=True)
        create = AsyncMock(
            return_value=SimpleNamespace(
                id="resp-search-prose",
                status="completed",
                output_text="如果是第一次去或者师傅下手重的话，确实可能会有点疼。",
                output=[SimpleNamespace(type="web_search_call")],
                usage=None,
            )
        )
        llm.client = SimpleNamespace(responses=SimpleNamespace(create=create))
        self.c.services.reply.config = llm.config
        self.c.services.reply.llm = llm
        self.c.services.memory.identities = None
        await self.c.services.reply.handle_message_event(event("@_bot 搓澡疼不疼"))
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(
            rows[-1]["content"], "如果是第一次去或者师傅下手重的话，确实可能会有点疼。"
        )
        self.assertEqual(create.await_count, 1)

        create.reset_mock()
        create.return_value = SimpleNamespace(
            id="blocked-1",
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="content_filter"),
            output_text="",
            output=[],
            usage=None,
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            await self.c.services.reply.handle_message_event(
                event("@_bot 敏感话题", message_id="m2")
            )
        self.assertIn("error=ContentBlockedError", "\n".join(captured.output))
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(rows[-1]["content"], self.c.config.fallback_replies["content_blocked"])
        self.assertNotEqual(
            self.c.config.fallback_replies["content_blocked"],
            self.c.config.fallback_replies["empty_llm"],
        )

    async def test_text_failure_never_sends_meme_or_records_assistant(self):
        self.c.feishu.fail = "text"
        with self.assertRaises(RuntimeError):
            await self.c.services.delivery.send(
                self.cid, "chat-fixture", "hello", meme_user_text="你好"
            )
        self.assertEqual(await self.c.message_repo.recent_messages(self.cid, 20), [])
        self.assertFalse(self.c.feishu.calls)

    async def test_meme_failures_keep_successful_text(self):
        for failure in ["upload", "image"]:
            self.c.llm.meme_responses.append(meme_selection("eat_rice", "来吃饭"))
            self.c.feishu.fail = failure
            await self.c.services.delivery.send(
                self.cid,
                "chat-fixture",
                "开饭！",
                mode="reaction",
                meme_user_text="来吃饭",
            )
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["meme_tag"] == "" for r in rows))

    async def test_consecutive_approved_memes_are_sent_and_upload_is_cached(self):
        self.c.llm.meme_responses.extend([meme_selection("eat_rice", "来吃饭")] * 11)
        for index in range(11):
            with patch("dafeiyu.services.delivery.time.time", return_value=1000 + index * 301):
                await self.c.services.delivery.send(
                    self.cid,
                    "chat-fixture",
                    "开饭！",
                    mode="reaction",
                    meme_user_text="来吃饭",
                )
                await asyncio.gather(*self.c.runtime.background_tasks)
        calls = self.c.feishu.calls
        self.assertEqual(sum(c[0] == "image" for c in calls), 11)
        self.assertEqual(sum(c[0] == "upload" for c in calls), 1)

    async def test_substantive_reply_has_no_meme(self):
        await self.c.services.delivery.send(
            self.cid,
            "chat-fixture",
            "开饭！",
            mode="substantive",
            meme_user_text="来吃饭",
        )
        self.assertEqual([call[0] for call in self.c.feishu.calls], ["text"])

    async def test_content_card_has_no_old_game_actions(self):
        await self.c.services.delivery.send(
            self.cid, "chat-fixture", "今天记一件事", as_card=True, source="diary"
        )
        card = self.c.feishu.calls[0][2]
        self.assertNotIn("action", str(card))
        with self.c.db.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM published_cards").fetchone()[0], 1)

    async def test_cooldown_and_no_new_humans_skip_interjection(self):
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        self.assertIsNone(
            await self.c.services.autonomous.evaluate_proactive_speaking(self.cid, state)
        )
        self.assertFalse(self.c.llm.calls)
        state["last_reply_ts"] = time.time()
        self.assertGreater(self.c.services.autonomous.min_gap_remaining(state, time.time()), 0)
        self.assertGreater(
            self.c.services.autonomous.speak_threshold(state, time.time()),
            self.c.config.proactive_base_threshold,
        )

    async def test_evaluator_sees_own_reply_and_honors_unanswered_topic(self):
        for role, text in [
            ("assistant", "刚说过"),
            ("user", "第一句"),
            ("user", "第二句"),
        ]:
            await self.c.message_repo.append_message(self.cid, role, text)
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        self.c.llm.responses.append(
            participation_eval(open_topic=0.8, reason="能接梗", topic="同一话题")
        )
        result = await self.c.services.autonomous.evaluate_proactive_speaking(self.cid, state)
        self.assertEqual((result.choice.reason, result.choice.topic), ("能接梗", "同一话题"))
        self.assertTrue(self.c.llm.call_options[-1]["decision"])
        self.assertIn("刚说过", self.c.llm.calls[-1][-1]["content"])
        state.update(last_proactive_topic="同一话题", last_proactive_answered=False)
        self.c.llm.responses.append(
            participation_eval(open_topic=0.8, reason="接着说", topic="同一话题")
        )
        self.assertIsNone(
            await self.c.services.autonomous.evaluate_proactive_speaking(self.cid, state)
        )

    async def test_locked_conversation_skips_autonomous_work(self):
        async with self.c.runtime.chat_lock(self.cid):
            self.assertFalse(
                await self.c.services.autonomous.maybe_interject(self.cid, "chat-fixture")
            )
            self.assertFalse(
                await self.c.services.autonomous.tick_conversation(self.cid, "chat-fixture")
            )
        self.assertFalse(self.c.llm.calls)

    def short_reply_timeout(self):
        config = replace(self.c.config, reply_timeout_sec=0.05)
        self.c.services.reply.config = self.c.services.autonomous.config = config

    async def test_hung_embedding_or_model_falls_back_and_releases_lock(self):
        self.short_reply_timeout()
        original = self.c.llm.embed_text, self.c.llm.chat_json

        async def hang(*args, **kwargs):
            await asyncio.Event().wait()

        for name in ("embed_text", "chat_json"):
            with self.subTest(hung=name):
                self.c.feishu.calls.clear()
                self.c.llm.embed_text, self.c.llm.chat_json = original
                setattr(self.c.llm, name, hang)
                await self.c.services.reply.handle_message_event(
                    event("@_bot 我上次说了什么", message_id=f"hung-{name}")
                )
                self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
                self.assertEqual(
                    self.c.feishu.calls[-1][-1],
                    self.c.config.fallback_replies["empty_llm"],
                )
        self.c.llm.embed_text, self.c.llm.chat_json = original
        self.c.services.reply.config = self.c.config
        await self.c.services.reply.handle_message_event(event("@_bot 还在吗", message_id="next"))
        self.assertEqual(self.c.feishu.calls[-1][-1], "在呢")

    async def test_hung_interjection_evaluation_and_generation_release_lock(self):
        self.short_reply_timeout()
        await self.c.message_repo.append_message(self.cid, "user", "聊点什么")
        state = await self.c.conversation_repo.load_conversation_state(self.cid)

        async def hang(*args, **kwargs):
            await asyncio.Event().wait()

        self.c.llm.chat_json = hang
        self.assertIsNone(
            await self.c.services.autonomous.evaluate_proactive_speaking(self.cid, state)
        )
        self.c.llm.embed_text = hang
        with self.assertRaises(TimeoutError):
            await self.c.services.autonomous.proactive_speak(self.cid, "chat-fixture", "测试")
        self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
        self.assertFalse(self.c.feishu.calls)

    async def test_background_tasks_are_cancelled_on_close(self):
        task = self.c.runtime.spawn(asyncio.sleep(100))
        await self.c.runtime.close()
        self.assertTrue(task.cancelled())


class DisplayNameTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = container(str(Path(self.tmp.name) / "new.db"))
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat-fixture")

    async def asyncTearDown(self):
        await self.c.runtime.close()
        self.tmp.cleanup()

    def prompt(self):
        return "\n".join(m["content"] for m in self.c.llm.chat_calls[-1])

    async def test_group_display_name_is_cached_presentation_not_identity(self):
        self.c.feishu.member_names = {"alice": "小夏"}
        await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        await self.c.services.reply.handle_message_event(
            event("@_bot 还在吗", message_id="message-2")
        )
        self.assertEqual(self.c.feishu.member_calls, ["chat-fixture"])
        self.assertIn('"可用称呼":"小夏"', self.prompt())
        self.assertNotIn("[群友 小夏 @ 你]", self.prompt())
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual({r["sender_name"] for r in rows if r["role"] == "user"}, {"小夏"})
        self.assertEqual(await self.c.services.memory.identities.aliases(self.cid), [])

    async def test_missing_name_or_legacy_placeholder_is_never_offered_as_a_name(self):
        self.c.feishu.fail = "members"
        await self.c.message_repo.append_message(
            self.cid, "user", "早上好", sender_name="群友-lice", sender_open_id="alice"
        )
        await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        self.assertIn('"可用称呼":null', self.prompt())
        self.assertNotIn("群友-", self.prompt())
        rows = await self.c.message_repo.recent_messages(self.cid, 20)
        self.assertEqual(rows[-2]["sender_name"], "")

    async def test_looked_up_names_do_not_enter_content(self):
        self.c.feishu.member_names = {"alice": "小夏", "other": "小明"}
        self.assertIsNone(
            await self.c.services.incoming.parse(event("你好", chat_type="p2p", mention=False))
        )
        self.assertEqual(self.c.feishu.member_calls, [])
        data = event("@_bot 你看 @_other")
        data["message"]["mentions"].append({"key": "@_other", "id": {"open_id": "other"}})
        message = await self.c.services.incoming.parse(data)
        self.assertNotIn("小明", message.text)
        self.assertNotIn("小明", message.evidence_text)

    async def test_slow_cold_lookup_continues_once_and_supplies_current_reply(self):
        incoming = self.c.services.incoming
        release = asyncio.Event()

        async def members(chat):
            await release.wait()
            return {"alice": "小夏"}

        lookup = AsyncMock(side_effect=members)
        self.c.feishu.chat_member_names = lookup
        with patch("dafeiyu.services.incoming.MEMBER_NAMES_WAIT_SEC", 0.01):
            item, other = await asyncio.gather(
                incoming.parse(event("@_bot 我是谁")),
                incoming.display_name("chat-fixture", "alice"),
            )
        self.assertEqual((item.sender_name, other), ("", ""))
        lookup.assert_awaited_once()
        release.set()
        await incoming.name_refreshes["chat-fixture"]
        await self.c.services.reply.generate(self.cid, [item], set())
        self.assertIn('"可用称呼":"小夏"', self.prompt())
        self.assertEqual(await incoming.display_name("chat-fixture", "alice"), "小夏")
        lookup.assert_awaited_once()

    async def test_refresh_failure_keeps_live_names_and_retries_after_cooldown(self):
        incoming = self.c.services.incoming
        key = "chat_member_names:chat-fixture"
        await self.c.system_repo.set_sys_cache(key, '{"alice":"小夏"}', 120)
        self.c.feishu.fail = "members"
        self.assertEqual(await incoming.display_name("chat-fixture", "alice"), "小夏")
        await incoming.name_refreshes["chat-fixture"]
        self.assertEqual(await incoming.display_name("chat-fixture", "alice"), "小夏")
        self.assertEqual(len(self.c.feishu.member_calls), 1)
        await self.c.system_repo.set_sys_cache("member_refresh:chat-fixture", "1", -1)
        self.c.feishu.fail = ""
        self.c.feishu.member_names = {"alice": "夏天"}
        await incoming.display_name("chat-fixture", "alice")
        await incoming.name_refreshes["chat-fixture"]
        self.assertEqual(await incoming.display_name("chat-fixture", "alice"), "夏天")
        self.assertEqual(len(self.c.feishu.member_calls), 2)

    async def test_membership_change_discards_inflight_names(self):
        async def members(chat):
            with self.c.db.connect() as conn:
                _group_event(conn, JOINED, self.cid, chat, {}, 100)
            return {"alice": "旧名字"}

        self.c.feishu.chat_member_names = AsyncMock(side_effect=members)
        incoming = self.c.services.incoming
        self.assertEqual(await incoming.display_name("chat-fixture", "alice"), "")
        self.c.feishu.chat_member_names = AsyncMock(return_value={"alice": "新名字"})
        self.assertEqual(await incoming.display_name("chat-fixture", "alice"), "新名字")

    async def test_slow_member_lookup_is_cancelled_and_reply_still_runs(self):
        cancelled = asyncio.Event()

        async def members(chat_id):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.c.feishu.chat_member_names = members
        with patch("dafeiyu.services.incoming.MEMBER_NAMES_TIMEOUT_SEC", 0.01):
            await asyncio.wait_for(
                self.c.services.reply.handle_message_event(event("@_bot 你好")), 1
            )
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.c.feishu.calls[-1][0], "reply")
        self.assertIn('"可用称呼":null', self.prompt())
        # The short retry cooldown prevents a lookup on every message.
        self.c.feishu.chat_member_names = AsyncMock(side_effect=AssertionError("cache miss"))
        await self.c.services.reply.handle_message_event(event("@_bot 再来", message_id="second"))
        self.c.feishu.chat_member_names.assert_not_awaited()


class ProcessingFeedbackTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = container(str(Path(self.tmp.name) / "new.db"))
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat-fixture")

    async def asyncTearDown(self):
        await self.c.runtime.close()
        self.tmp.cleanup()

    async def finish_feedback(self):
        await asyncio.gather(*list(self.c.runtime.background_tasks))

    async def test_reaction_spans_processing_and_is_removed_after_reply(self):
        seen = []
        original = self.c.feishu.delete_reaction

        async def delete(message_id, reaction_id):
            seen.append([c[0] for c in self.c.feishu.calls])
            await original(message_id, reaction_id)

        self.c.feishu.delete_reaction = delete
        await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        await self.finish_feedback()
        self.assertEqual(
            self.c.feishu.reactions,
            [("add", "message-1", "Typing"), ("delete", "message-1", "reaction-message-1")],
        )
        self.assertEqual(seen, [["identity", "reply"]])

    async def test_observed_and_fallback_messages_get_no_reaction(self):
        await self.c.services.reply.handle_message_event(event("随便聊聊", mention=False))
        await self.c.services.reply.handle_message_event(
            event({"file_key": "f"}, message_type="file", message_id="message-2")
        )
        self.assertEqual(self.c.feishu.reactions, [])

    async def test_reaction_failure_never_blocks_reply(self):
        self.c.feishu.fail = "reaction"
        await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        self.assertEqual(self.c.feishu.calls[-1][0], "reply")
        self.assertEqual(self.c.feishu.reactions, [])

    async def test_reaction_is_cleared_when_generation_or_delivery_fails(self):
        self.c.llm.fail = True
        await self.c.services.reply.handle_message_event(event("@_bot 你好"))
        await self.finish_feedback()
        self.c.llm.fail = False
        self.c.feishu.fail = "reply"
        await self.c.services.reply.handle_message_event(
            event("@_bot 再来", message_id="message-2")
        )
        await self.finish_feedback()
        self.assertEqual(
            [r[:2] for r in self.c.feishu.reactions],
            [
                ("add", "message-1"),
                ("delete", "message-1"),
                ("add", "message-2"),
                ("delete", "message-2"),
            ],
        )

    async def test_style_runs_alongside_identity_routing_and_recall_keeps_resolution(self):
        style_started = asyncio.Event()
        recalled = []

        async def style(*args, **kwargs):
            style_started.set()
            return "", []

        async def resolve(*args, **kwargs):
            await asyncio.wait_for(style_started.wait(), 1)
            return ConversationDecision({"resolved"}, "\n【路由】")

        async def recall(
            conversation_id, *, query, subject_ids, people, identity_block, expected_revision, with_evidence
        ):
            self.assertEqual(expected_revision, 0)
            self.assertIn("本轮人物对照表", identity_block)
            recalled.append(subject_ids)
            return ""

        self.c.services.style.render_examples_block = style
        self.c.services.memory.identities.decide_conversation = resolve
        self.c.services.memory.build_recall_block = recall
        reply = await self.c.services.reply.generate(self.cid, [await self.message()], set())
        self.assertEqual(reply.text, "在呢")
        self.assertEqual(recalled, [{"resolved"}])
        self.assertIn("【路由】", "\n".join(m["content"] for m in self.c.llm.chat_calls[-1]))

    async def test_recall_failure_cancels_style_retrieval(self):
        cancelled = asyncio.Event()

        async def style(*args, **kwargs):
            try:
                await asyncio.sleep(100)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def recall(*args, **kwargs):
            await asyncio.sleep(0)
            raise RuntimeError("fixture recall failure")

        self.c.services.style.render_examples_block = style
        self.c.services.memory.build_recall_block = recall
        with self.assertRaises(RuntimeError):
            await self.c.services.reply.generate(self.cid, [await self.message()], set())
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.c.llm.chat_calls, [])

    async def test_slow_reaction_add_and_delete_do_not_hold_conversation_lock(self):
        original_add = self.c.feishu.add_reaction
        original_delete = self.c.feishu.delete_reaction
        release_add, release_delete = asyncio.Event(), asyncio.Event()
        delete_started = asyncio.Event()

        async def add(*args):
            await release_add.wait()
            return await original_add(*args)

        async def delete(*args):
            delete_started.set()
            await release_delete.wait()
            await original_delete(*args)

        self.c.feishu.add_reaction = add
        self.c.feishu.delete_reaction = delete
        try:
            await asyncio.wait_for(
                self.c.services.reply.handle_message_event(event("@_bot 第一条")), 1
            )
            self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
            release_add.set()
            await asyncio.wait_for(delete_started.wait(), 1)
            await asyncio.wait_for(
                self.c.services.reply.handle_message_event(
                    event("@_bot 第二条", message_id="second")
                ),
                1,
            )
            self.assertEqual(sum(call[0] == "reply" for call in self.c.feishu.calls), 2)
            self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
        finally:
            release_add.set()
            release_delete.set()
            await self.finish_feedback()
        self.assertEqual(sum(r[0] == "delete" for r in self.c.feishu.reactions), 2)

    async def test_reaction_add_and_delete_have_bounded_waits(self):
        async def hang(*args):
            await asyncio.Event().wait()

        with patch("dafeiyu.services.reply_service.REACTION_TIMEOUT_SEC", 0.01):
            self.c.feishu.add_reaction = hang
            self.assertEqual(await self.c.services.reply._acknowledge("message"), "")
            self.c.feishu.delete_reaction = hang
            added = asyncio.create_task(asyncio.sleep(0, result="reaction"))
            await asyncio.wait_for(
                self.c.services.reply._clear_acknowledgement(self.cid, "message", added), 1
            )

    async def test_style_failure_cancels_recall_without_waiting_for_it(self):
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def recall(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def style(*args, **kwargs):
            await started.wait()
            raise RuntimeError("fixture style failure")

        self.c.services.reply._recall = recall
        self.c.services.style.render_examples_block = style
        with self.assertRaisesRegex(RuntimeError, "fixture style failure"):
            await asyncio.wait_for(
                self.c.services.reply.generate(self.cid, [await self.message()], set()), 1
            )
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.c.llm.chat_calls, [])

    async def test_generation_cancellation_stops_both_retrieval_branches(self):
        started = [asyncio.Event(), asyncio.Event()]
        cancelled = [asyncio.Event(), asyncio.Event()]

        async def branch(index, *args, **kwargs):
            started[index].set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled[index].set()

        self.c.services.reply._recall = lambda *a, **kw: branch(0, *a, **kw)
        self.c.services.style.render_examples_block = lambda *a, **kw: branch(1, *a, **kw)
        task = asyncio.create_task(
            self.c.services.reply.generate(self.cid, [await self.message()], set())
        )
        try:
            await asyncio.wait_for(asyncio.gather(*(s.wait() for s in started)), 1)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(all(s.is_set() for s in cancelled))

    async def message(self):
        return await self.c.services.incoming.parse(event("@_bot 小林喜欢什么"))
