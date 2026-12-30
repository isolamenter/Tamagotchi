"""Successful recovery and negative controls for Feishu inbox and publication guards."""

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
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.visibility import publication_blocked, put
from dafeiyu.services.feishu_events import RECALL, RECEIVE
from tests.helpers import container, event, make_config, participation_eval
from tests.test_feishu_recovery import CHAT, TENANT, header


class RetryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.db"
        self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)
        self.events = self.c.services.events

    async def asyncTearDown(self):
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))

    async def accept(self, mid, text="你好"):
        return await self.events.accept(
            header(RECEIVE, mid), event("@_bot " + text, message_id=mid)
        )

    async def recall(self, mid):
        await self.events.accept(
            header(RECALL, "recall-" + mid), dict(chat_id=CHAT, message_id=mid)
        )

    async def test_restart_after_preflight_error_recovers_each_merged_input_once(self):
        self.c.services.reply.config = replace(self.c.config, reply_debounce_sec=0.04)
        keys = [await self.accept(mid) for mid in ("q1", "q2")]
        with patch.object(self.c.message_repo, "begin_delivery", side_effect=OSError):
            await self.events.process(keys[-1])
            await asyncio.gather(*tuple(self.events.running.values()))
        self.assertEqual(len(self.events._pending(None)), 2)
        self.assertFalse(await self.c.message_repo.delivery_review(self.cid, 10))
        self.assertFalse(any(op == "reply" for op, *_ in self.c.feishu.calls))
        restart = container(self.path)
        self.addAsyncCleanup(restart.runtime.close)
        restart.services.reply.config = replace(restart.config, reply_debounce_sec=0.04)
        with patch("time.time", return_value=time.time() + 60):
            await restart.services.events.verify(startup=True)
            await restart.services.events.process()
            await asyncio.gather(*tuple(restart.services.events.running.values()))
        self.assertFalse(restart.services.events._pending(None))
        rows = await restart.message_repo.recent_messages(self.cid, 10)
        self.assertEqual([r["role"] for r in rows], ["user", "user", "assistant"])
        self.assertEqual([r["source_message_id"] for r in rows[:2]], ["q1", "q2"])
        self.assertEqual(sum(op == "reply" for op, *_ in restart.feishu.calls), 1)
        await asyncio.gather(*tuple(restart.runtime.background_tasks))

    async def test_timeout_after_reservation_never_replays(self):
        key = await self.accept("timeout")
        self.c.feishu.reply_text = AsyncMock(side_effect=TimeoutError)
        await self.events.process(key)
        self.assertEqual(self.c.feishu.reply_text.await_count, 1)
        self.assertFalse(self.events._pending(None))
        (row,) = await self.c.message_repo.delivery_review(self.cid, 10)
        self.assertEqual(row["status"], "uncertain")
        restarted = container(self.path)
        self.addAsyncCleanup(restarted.runtime.close)
        await restarted.services.events.process(key)
        self.assertFalse(restarted.feishu.calls)
        self.assertFalse(
            await restarted.services.events.accept(
                header(RECEIVE, "retry"), event("@_bot 重推", message_id="timeout")
            )
        )

    async def test_failed_restriction_remains_closed_until_retry_after_restart(self):
        key = await self.accept("privacy", "不要在日记里写我")
        with patch("dafeiyu.repositories.house_repo.set_member_policy", side_effect=OSError):
            await self.events.process(key)
        other = await self.c.conversation_repo.get_or_create_conversation("another")
        restarted = container(self.path)
        self.addAsyncCleanup(restarted.runtime.close)
        with restarted.db.connect() as db:
            self.assertTrue(publication_blocked(db, self.cid))
            self.assertFalse(publication_blocked(db, other))
        with self.assertRaises(DeliveryRejected):
            await restarted.message_repo.begin_delivery(self.cid, "interactive", source="dream")
        await restarted.services.events.process(key)
        self.assertFalse(restarted.services.events._pending(None))
        with restarted.db.connect() as db:
            self.assertFalse(publication_blocked(db, self.cid))
        policy = json.loads(await restarted.system_repo.get_sys_cache(f"member:{self.cid}:alice"))
        self.assertTrue(policy["no_public"])
        await asyncio.gather(*tuple(restarted.runtime.background_tasks))

    async def test_unrelated_question_delivered_after_other_thread_changes(self):
        await self.c.message_repo.append_message(
            self.cid, "user", "别的话题", source_message_id="b", thread_id="blue"
        )
        request = event("@_bot 看红色", message_id="r")
        request["message"]["thread_id"] = "red"
        original = self.c.llm.chat_json

        async def decide(*args, **kwargs):
            output = await original(*args, **kwargs)
            if kwargs.get("decision"):
                await self.recall("b")
            return output

        self.c.llm.chat_json = decide
        self.c.feishu.reply_text = AsyncMock(return_value="answer")
        await self.events.process(await self.events.accept(header(RECEIVE, "red"), request))
        self.c.feishu.reply_text.assert_awaited_once()
        self.assertTrue(self.c.feishu.reply_text.await_args.kwargs["reply_in_thread"])
        self.assertEqual(
            [
                r["source_message_id"]
                for r in await self.c.message_repo.recent_messages(self.cid, 10)
            ],
            ["r", "answer"],
        )

    async def test_unrelated_ready_diary_is_still_sendable(self):
        day, _ = self.c.state_domain.local_date_hour(time.time())
        s = self.c.services.scheduled
        diary = next(e for e in self.c.config.scheduled_events if e["kind"] == "diary")
        await self.c.message_repo.append_message(
            self.cid, "user", "其他", source_message_id="other"
        )
        ref = await self.c.message_repo.append_message(
            self.cid, "user", "独立作品", source_message_id="author", sender_open_id="bob"
        )
        with self.c.db.connect() as db:
            put(
                db,
                f"daily_diary:{self.cid}",
                dict(
                    date=day,
                    text="独立作品",
                    ready=True,
                    evidence=[dict(message_id=ref, quote="独立作品")],
                ),
            )
        job = await s._load(self.cid, "diary", day)
        await s._prepare(self.cid, diary, day, job)
        await self.recall("other")
        with self.assertRaises(DiaryNotReady):
            await s._check_publication(self.cid, "diary", job)
        await s.speak(self.cid, CHAT, diary, day)
        self.assertEqual(sum(op == "card" for op, *_ in self.c.feishu.calls), 1)
        self.assertIn("独立作品", str(self.c.feishu.calls))

    async def test_quoted_audio_is_used_once_for_fast_followup_without_becoming_history(self):
        incoming = self.c.services.incoming
        incoming.context.config = replace(self.c.config, feishu_asr_enabled=True)
        auto = self.c.services.autonomous
        auto.config = replace(self.c.config, followup_debounce_sec=0.01, followup_min_gap_sec=0.01)
        await self.c.message_repo.append_message(
            self.cid, "assistant", "讲到哪了？", source_message_id="bot", ts=time.time() - 30
        )
        self.c.feishu.download_file = AsyncMock(return_value=b"fixture")
        self.c.feishu.recognize_audio = AsyncMock(return_value="只听这一次")
        audio = event(
            {"file_key": "sample"}, message_id="voice", message_type="audio", mention=False
        )
        audio["message"]["parent_id"] = "bot"
        self.c.llm.responses.extend(
            [
                participation_eval(continuation=1, topic="问答", reason="追问"),
                json.dumps(dict(reply_mode="normal", reply="复述只听这一次", speaker_name="")),
            ]
        )
        with patch("dafeiyu.services.incoming.decode_pcm", AsyncMock(return_value=b"pcm")):
            await self.events.process(await self.events.accept(header(RECEIVE, "voice"), audio))
        await asyncio.wait_for(auto.followups[self.cid].task, 2)
        self.assertIn("只听这一次", str(self.c.llm.chat_calls))
        self.assertIn("复述只听这一次", str(self.c.feishu.calls))
        self.assertFalse(self.c.runtime.audio_turns)
        self.assertNotIn(
            "只听这一次", str(await self.c.conversation_repo.load_conversation_context(self.cid))
        )
        self.assertNotIn(
            "只听这一次", str((await self.c.memory_repo.get_compress_context(self.cid))[-1])
        )

    async def test_estimates_need_explicit_rates_and_metrics_require_gm(self):
        for price in ("-1", "0.2", "NaN", "inf"):
            with self.assertRaises(ValueError):
                make_config(TTS_PRICE_PER_MILLION_CHARS=price)
        self.assertIsNone(make_config().tts_price_per_million_chars)
        self.assertEqual(
            make_config(ASR_PRICE_PER_MINUTE="0", VOICE_PRICE_CURRENCY="cny").voice_price_currency,
            "CNY",
        )
        with patch("dafeiyu.app.build_container", return_value=self.c):
            client = TestClient(create_app(self.c.config))
        self.addCleanup(client.close)
        for endpoint, field in (("voice-usage", "usage"), ("campaign-metrics", "campaigns")):
            path = f"/gm/conversations/{self.cid}/{endpoint}"
            self.assertEqual(client.get(path).status_code, 401)
            r = client.get(path, headers={"X-GM-Token": self.c.config.gm_token})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()[field], [])

    async def test_aggregate_feedback_is_not_a_chat_or_a_personal_vote(self):
        from tests.test_feishu_recovery import REACTION

        for idx in range(2):
            await self.c.message_repo.append_message(
                self.cid, "user", "合成内容", sender_open_id="speaker", source_message_id=f"m{idx}"
            )
        await self.c.message_repo.append_message(
            self.cid, "user", "图片", content_kind="image", sender_open_id="other"
        )
        for n, emoji in enumerate(("HEART", "SMILE")):
            await self.events.accept(
                header(REACTION, f"r{n}"),
                dict(
                    message_id="m1",
                    operator_type="user",
                    user_id={"open_id": "reactor"},
                    reaction_type={"emoji_type": emoji},
                    action_time="123",
                ),
            )
        with patch("dafeiyu.app.build_container", return_value=self.c):
            client = TestClient(create_app(self.c.config))
        self.addCleanup(client.close)
        path = f"/gm/conversations/{self.cid}/interaction-metrics"
        self.assertEqual(client.get(path).status_code, 401)
        response = client.get(path, headers={"X-GM-Token": self.c.config.gm_token})
        self.assertEqual(
            response.json()["last_seven_days"],
            {"speakers": 1, "text_messages": 2, "active_reactions": 2, "reacted_messages": 1},
        )
        self.assertEqual(response.json()["since_startup"]["answered"], 0)
        self.assertNotIn("reactor", response.text)
        self.assertNotIn("合成内容", response.text)
