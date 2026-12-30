"""Cross-service replays use synthetic IM events, never a live app or a model."""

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
from dafeiyu.domain.consolidation import DiaryNotReady
from dafeiyu.repositories.house_repo import member_policy
from dafeiyu.repositories.visibility import value, visible
from dafeiyu.services.feishu_events import ADDED, RECALL, RECEIVE, REMOVED
from tests.helpers import container, event, make_config
from tests.test_daily_life import result
from tests.test_feishu_recovery import CHAT, REACTION, TENANT, header
from tests.test_reflection import NOW


class FeishuIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = container(str(Path(tmp.name) / "events.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.events = self.c.services.events
        self.messages = self.c.message_repo
        self.groups = self.c.conversation_repo
        self.cid = await self.groups.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache(f"tenant:{CHAT}", TENANT)

    async def recall(self, mid):
        await self.events.accept(
            header(RECALL, "recall_" + mid), dict(chat_id=CHAT, message_id=mid)
        )

    async def react(self, who, at, *, add=True, emoji="LAUGH", operator="user", mid="target"):
        kind = REACTION if add else REACTION.replace("created", "deleted")
        await self.events.accept(
            header(kind, f"{who}-{at}-{emoji}-{operator}-{add}"),
            dict(
                message_id=mid,
                action_time=str(at),
                operator_type=operator,
                user_id={"open_id": who},
                reaction_type={"emoji_type": emoji},
            ),
        )

    async def test_webhook_app_tenant_and_private_filters(self):
        self.c.config = replace(self.c.config, feishu_tenant_key=TENANT)
        with patch("dafeiyu.app.build_container", return_value=self.c):
            web = TestClient(create_app(self.c.config))
        self.addCleanup(web.close)
        h = dict(header(RECEIVE, "verified"), token="verify-fixture")
        for invalid in ({"app_id": "other"}, {"tenant_key": "other"}, {"app_id": None}):
            response = web.post(
                "/feishu/webhook", json={"header": {**h, **invalid}, "event": event("a")}
            )
            self.assertEqual(response.status_code, 401)
        for sender, chat_type in (("app", "group"), ("system", "group"), ("user", "p2p")):
            payload = event("@_bot 你好", chat_type=chat_type)
            payload["sender"]["sender_type"] = sender
            response = web.post("/feishu/webhook", json={"header": h, "event": payload})
            self.assertEqual(response.status_code, 200)
        self.assertFalse(self.c.feishu.calls)
        self.assertFalse(self.c.llm.calls)
        self.assertFalse(self.events._pending(None))
        for kwargs in (
            dict(FEISHU_CAMPAIGNS_ENABLED="true"),
            dict(HOUSE_URL="http://invalid", FEISHU_TENANT_KEY=TENANT),
        ):
            with self.assertRaises(ValueError):
                make_config(**kwargs)

    async def test_membership_uncertain_then_removed_rejoined(self):
        self.c.feishu.is_in_chat = AsyncMock(side_effect=TimeoutError)
        await self.events.verify(startup=True)
        self.assertFalse(await self.groups.is_active_group(self.cid))
        self.assertFalse(await self.groups.tick_targets())
        fresh = event("@_bot 你好")
        fresh["message"]["create_time"] = str(int(time.time() * 1000))
        key = await self.events.accept(header(RECEIVE, "msg"), fresh)
        self.assertTrue(await self.groups.is_active_group(self.cid))
        await self.events.accept(header(REMOVED, "other", 50), dict(chat_id=CHAT, app_id="other"))
        self.assertTrue(await self.groups.is_active_group(self.cid))
        await self.events.accept(header(REMOVED, "remove", 100), dict(chat_id=CHAT))
        self.assertFalse(await self.groups.set_group_enabled(self.cid, True))
        await self.events.accept(header(ADDED, "late", 90), dict(chat_id=CHAT))
        self.assertFalse(await self.groups.set_group_enabled(self.cid, True))
        await self.events.accept(header(ADDED, "new", 110), dict(chat_id=CHAT))
        self.assertFalse(await self.groups.is_active_group(self.cid))
        await self.events.process(key)
        self.assertFalse(self.c.feishu.calls)
        self.assertTrue(await self.groups.set_group_enabled(self.cid, True))
        await self.events.accept(header(ADDED, "newroom"), dict(chat_id="unseen"))
        self.assertIsNone(await self.groups.find_conversation("unseen"))

    async def test_aggregate_cancel_late_and_typing_without_fresh_activity(self):
        await self.react("u0", 200, add=False)
        await self.messages.append_message(
            self.cid, "assistant", "朝霞", source_message_id="target"
        )
        await self.react("u0", 100)
        self.events._reconcile()
        for n in range(1, 5):
            await self.react(f"u{n}", 100)
            await self.react(f"u{n}", 100)
        await self.react("u2", 123, emoji="HEART")
        await self.react("u5", 345, emoji="Typing")
        await self.react("u6", 455, operator="app")
        await self.react("u7", 510)
        await self.react("u7", 510, add=False)
        self.assertEqual(
            await self.messages.feedback(self.cid, ["target"]),
            {"target": {"people": 4, "reactions": {"LAUGH": 4, "HEART": 1}}},
        )
        self.assertEqual(len(await self.messages.recent_messages(self.cid, 40)), 1)
        self.assertFalse(self.c.llm.calls)
        self.assertFalse(self.c.feishu.calls)
        await self.recall("target")
        self.assertEqual(await self.messages.feedback(self.cid, ["target"]), {})

    async def test_two_topics_never_share_prompt_or_target(self):
        reply = self.c.services.reply
        reply.config = replace(reply.config, reply_debounce_sec=0.05)
        messages = []
        for topic in ("代码甲", "征名乙"):
            mid = "a" if topic == "代码甲" else "b"
            msg = event("@_bot " + topic, message_id=mid)
            msg["message"].update(thread_id="t" + mid, root_id="r" + mid)
            messages.append(msg)
        self.c.feishu.reply_text = AsyncMock(side_effect=["bot1", "bot2"])
        await asyncio.gather(*(reply.handle_message_event(m) for m in messages))
        self.assertEqual(len(self.c.llm.chat_calls), 2)
        for call, request in zip(
            self.c.feishu.reply_text.await_args_list, self.c.llm.chat_calls, strict=True
        ):
            self.assertTrue(call.kwargs["reply_in_thread"])
            self.assertTrue(call.kwargs["uuid"])
            a = call.args[0] == "a"
            self.assertIn("代码甲" if a else "征名乙", str(request))
            self.assertNotIn("征名乙" if a else "代码甲", str(request))
        rows = await self.messages.recent_messages(self.cid, 10)
        self.assertEqual({r["thread_id"] for r in rows}, {"ta", "tb"})
        self.assertEqual({r["root_id"] for r in rows if r["role"] == "user"}, {"ra", "rb"})

    async def test_slow_media_cannot_be_overtaken_and_recall_keeps_other_request(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def download(mid, key):
            started.set()
            await release.wait()
            return None

        self.c.feishu.download_image = download
        first = event({"image_key": "fixture"}, message_id="image", message_type="image")
        second = event("@_bot 现在几点", message_id="question")
        keys = [
            await self.events.accept(header(RECEIVE, str(i)), msg)
            for i, msg in enumerate([first, second])
        ]
        processing = asyncio.create_task(self.events.process(keys[-1]))
        await asyncio.wait_for(started.wait(), 1)
        self.assertFalse(self.c.llm.calls)
        await self.recall("image")
        release.set()
        await asyncio.wait_for(processing, 2)
        self.assertEqual(
            [r["content"] for r in await self.messages.recent_messages(self.cid, 10)],
            ["现在几点", "在呢"],
        )
        self.assertFalse(await self.events.accept(header(RECEIVE, "retry"), first))

    async def test_recall_during_generation_and_recall_before_receive(self):
        await self.recall("before")
        self.assertIsNone(
            await self.events.accept(
                header(RECEIVE, "again"), event("@_bot 一", message_id="before")
            )
        )
        original = self.c.llm.chat_json

        async def model(*args, **kwargs):
            if not kwargs.get("decision"):
                await self.recall("during")
            return await original(*args, **kwargs)

        self.c.llm.chat_json = model
        await self.c.services.reply.handle_message_event(event("@_bot 二", message_id="during"))
        self.assertFalse(await self.messages.recent_messages(self.cid, 15))
        self.assertFalse(any(op == "reply" for op, *_ in self.c.feishu.calls))

    async def test_recall_during_sol_invalidates_all_derived_candidates(self):
        cfg = replace(
            self.c.config,
            long_term_model="sol",
            reflection={**self.c.config.reflection, "daily_life": True},
        )
        self.c.services.daily_life.config = self.c.services.reflection.config = cfg
        with patch("time.time", return_value=NOW):
            mid = await self.messages.append_message(
                self.cid, "user", "我喜欢朝霞", sender_open_id="alice", source_message_id="target"
            )
            await self.react("u1", 100)

            async def model(messages, **opts):
                body = json.loads(messages[-1]["content"])
                self.assertEqual(body["interactions"][0]["people"], 1)
                self.assertNotIn("u1", str(body))
                await self.recall("target")
                return result()

            self.c.llm.chat_json = AsyncMock(side_effect=model)
            await self.c.services.daily_life.run(self.cid)
            self.c.llm.chat_json.assert_awaited_once()
            with self.c.db.connect() as conn:
                self.assertFalse(visible(conn, self.cid, mid))
                for key in (
                    "life_job",
                    "daily_diary",
                    "public_materials",
                    "life_cycle",
                    "interaction_until",
                ):
                    self.assertIsNone(value(conn, f"{key}:{self.cid}"))

    async def test_recall_removes_matching_evidence_from_recall_and_compression(self):
        mid = await self.messages.append_message(
            self.cid, "user", "我叫橙子", sender_open_id="alice", source_message_id="target"
        )
        refs = json.dumps([{"message_id": mid, "quote": "橙子"}])
        with self.c.db.connect() as db:
            db.execute(
                """INSERT INTO identity_aliases(conversation_id,subject_open_id,alias,status,evidence,created_at,source_until_id)
                       VALUES(?, 'alice','橙子','confirmed',?,1,?)""",
                (self.cid, refs, mid),
            )
            db.execute(
                """INSERT INTO memories(conversation_id,kind,what,created_at,subject_ids,evidence)
                       VALUES(?,'reality','橙子',1,'["alice"]',?)""",
                (self.cid, refs),
            )
        self.assertTrue(await self.c.memory_repo.subject_cards(self.cid, {"alice"}))
        await self.recall("target")
        self.assertFalse(await self.c.memory_repo.subject_cards(self.cid, {"alice"}))
        self.assertFalse(await self.c.services.memory.identities.aliases(self.cid))
        self.assertFalse((await self.c.memory_repo.get_compress_context(self.cid))[-1])
        self.assertFalse((await self.groups.load_conversation_context(self.cid))[0])
        self.assertFalse(await self.c.services.reply._quoted_context(self.cid, "target"))
        with self.c.db.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM messages").fetchone()[0], 1)

    async def test_recall_after_narration_prevents_original_card_and_audio(self):
        await self.messages.append_message(
            self.cid, "user", "分享朝霞", sender_open_id="alice", source_message_id="target"
        )
        s = self.c.services.scheduled
        day, _ = self.c.state_domain.local_date_hour(time.time())
        s.config = replace(s.config, tts_model="fixture", tts_voice="voice")
        diary = next(e for e in s.config.scheduled_events if e["kind"] == "diary")
        await self.c.system_repo.set_sys_cache(
            f"daily_diary:{self.cid}",
            json.dumps(dict(date=day, text="朝霞", ready=True, evidence=[])),
        )

        async def narration(*a, **kw):
            self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
            await self.recall("target")
            return {"file_key": "old-audio"}

        self.c.services.delivery.narration = AsyncMock(side_effect=narration)
        with self.assertRaises(DiaryNotReady):
            await s.speak(self.cid, CHAT, diary, day)
        self.c.services.delivery.narration.assert_awaited_once()
        self.assertFalse(self.c.feishu.calls)
        self.assertNotIn("old-audio", str(await s._load(self.cid, "diary", day)))

    async def test_old_preference_commands_do_not_change_visibility(self):
        await self.messages.append_message(
            self.cid, "user", "这件事", sender_name="橙子", sender_open_id="alice"
        )
        await self.messages.append_message(
            self.cid, "assistant", "不用署名的故事", source="diary", source_message_id="anon"
        )
        await self.messages.append_message(
            self.cid, "assistant", "橙子的故事", source="diary", source_message_id="named"
        )
        for i, text in enumerate(("别在日记里写我的名字", "别把我写进日记", "不要主动追问我")):
            await self.c.services.reply.handle_message_event(event("@_bot " + text, message_id=f"pref{i}"))
        self.assertTrue(await self.messages.find_by_source_message_id(self.cid, "anon"))
        self.assertTrue(await self.messages.find_by_source_message_id(self.cid, "named"))
        with self.c.db.connect() as db:
            policy = member_policy(db, self.cid, "alice")
            self.assertFalse(policy["no_credit"])
            self.assertFalse(policy["no_followup"])
            self.assertFalse(policy["no_public"])

    async def test_batch_receipts_and_derived_reply_hidden_if_first_source_recalled(self):
        self.c.services.reply.config = replace(self.c.config, reply_debounce_sec=0.03)
        await asyncio.gather(
            *(
                self.c.services.reply.handle_message_event(event("@_bot " + text, message_id=mid))
                for mid, text in [("first", "早安"), ("last", "你好")]
            )
        )
        self.assertEqual(len(self.c.llm.chat_calls), 1)
        await self.recall("first")
        history = await self.messages.recent_messages(self.cid, 10)
        self.assertEqual([r["source_message_id"] for r in history], ["last"])
        with patch("dafeiyu.app.build_container", return_value=self.c):
            web = TestClient(create_app(self.c.config))
        self.addCleanup(web.close)
        path = f"/gm/conversations/{self.cid}/deliveries"
        self.assertEqual(web.get(path).status_code, 401)
        response = web.get(path, headers={"X-GM-Token": "admin-fixture"})
        self.assertEqual(response.status_code, 200)
        (row,) = response.json()["deliveries"]
        self.assertTrue(row["hidden"])
        self.assertEqual(row["status"], "sent")
        self.assertNotIn("早安", response.text)

    async def test_old_duplicate_does_not_bypass_unknown_membership(self):
        msg = event("@_bot 问题", message_id="persisted")
        await self.messages.append_message(self.cid, "user", "问题", source_message_id="persisted")
        self.c.feishu.is_in_chat = AsyncMock(side_effect=TimeoutError)
        await self.events.verify(startup=True)
        self.assertFalse(await self.events.accept(header(RECEIVE, "late"), msg))
        self.assertFalse(await self.groups.is_active_group(self.cid))
