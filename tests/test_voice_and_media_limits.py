"""Offline checks for per-turn resources, synthetic speech meters and cache lifetimes."""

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
from dafeiyu.services.feishu_events import RECALL
from tests.helpers import container, event
from tests.test_feishu_media import quote
from tests.test_feishu_recovery import CHAT, TENANT, header


class MediaBoundaries(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = container(str(Path(tmp.name) / "voice.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache(f"tenant:{CHAT}", TENANT)
        self.delivery = self.c.services.delivery
        self.incoming = self.c.services.incoming
        self.scheduled = self.c.services.scheduled
        self.c.llm.client = object()
        self.c.feishu.upload_audio = AsyncMock(return_value="voice-only")
        self.config = replace(
            self.c.config,
            tts_model="model",
            tts_voice="voice",
            feishu_asr_enabled=True,
            tts_price_per_million_chars=5.0,
            asr_price_per_minute=0.6,
            voice_price_currency="CNY",
        )
        self.delivery.config = self.scheduled.config = self.incoming.context.config = self.config
        self.enterContext(
            patch("dafeiyu.services.delivery.shutil.which", return_value="/fixture/ffmpeg")
        )

    async def asyncTearDown(self):
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))

    async def test_on_demand_source_survives_until_recalled_without_chat(self):
        self.c.feishu.get_message = AsyncMock(
            return_value=dict(
                message_id="old",
                chat_id=CHAT,
                sender={"sender_type": "user"},
                msg_type="file",
                body={"content": json.dumps({"file_key": "a", "file_name": "example.txt"})},
            )
        )
        self.c.feishu.download_file = AsyncMock(return_value=b"ephemeral-only")
        item = await self.incoming.parse(quote("q1", "读一下附件", parent="old"))
        self.assertIn("ephemeral-only", item.text)
        self.assertEqual(item.persisted_text, "读一下附件")
        self.assertEqual(item.media_source_id, "old")
        await self.c.services.events.accept(header(RECALL, "recalled"), dict(message_id="old"))
        self.assertIsNone(await self.c.system_repo.get_sys_cache(f"media:{self.cid}:old"))
        await self.incoming.parse(quote("q2", "读一下附件", parent="old"))
        self.c.feishu.get_message.assert_awaited_once()
        self.c.feishu.download_file.assert_awaited_once()

    async def test_refusal_does_not_even_lookup_uncached_media(self):
        self.c.feishu.get_message = AsyncMock()
        for text in ["请别下载文件", "不用听这条语音", "这个附件直接忽略", "不需要分析视频"]:
            item = await self.incoming.parse(quote("q", text, parent="old"))
            self.assertFalse(item.media_source_id)
        self.c.feishu.get_message.assert_not_awaited()

    async def test_withdrawal_before_original_and_old_withdrawal_after_reteach(self):
        await self.incoming.parse(
            event({"file_key": "file"}, message_type="sticker", message_id="sticker", mention=False)
        )
        for i, (at, phrase, active) in enumerate(
            [
                (100, "撤回我的教学", False),
                (90, "这张是收工", False),
                (100, "这张是收工", False),
                (120, "这张是打烊", True),
                (110, "撤回我的教学", True),
            ]
        ):
            body = quote(f"q{i}", phrase)
            body["message"]["create_time"] = str(at * 1000)
            await self.incoming.parse(body)
            self.assertEqual(bool(await self.incoming.stickers.list(self.cid)), active)

    async def test_per_group_usage_counts_calls_not_cache_hits_and_keeps_old_rates(self):
        tts = AsyncMock(side_effect=[(b"opus", 600), TimeoutError(), (b"opus", 710)])
        with patch("dafeiyu.services.delivery.synthesize", tts):
            first = await self.delivery.narration(self.cid, "甲乙丙")
            self.assertEqual(await self.delivery.narration(self.cid, "甲乙丙"), first)
            self.assertIsNone(await self.delivery.narration(self.cid, "超时"))
            self.delivery.config = replace(
                self.config, tts_price_per_million_chars=None, voice_price_currency=""
            )
            await self.delivery.narration(self.cid, "另一段")
        self.assertEqual(tts.await_count, 3)
        self.c.feishu.download_file = AsyncMock(return_value=b"compressed")
        self.c.feishu.recognize_audio = AsyncMock(return_value="合成语音的私有文字")
        with patch("dafeiyu.services.incoming.decode_pcm", AsyncMock(return_value=b"x" * 32000)):
            item = await self.incoming.parse(
                event({"file_key": "secret-key"}, message_type="audio")
            )
        self.assertNotIn("私有", item.persisted_text)
        self.assertIn("私有", item.text)
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        self.assertEqual(await self.delivery.voice_usage(other), [])
        with patch("dafeiyu.app.build_container", return_value=self.c):
            web = TestClient(create_app(self.c.config))
        self.addCleanup(web.close)
        path = f"/gm/conversations/{self.cid}/voice-usage"
        self.assertEqual(web.get(path).status_code, 401)
        response = web.get(path, headers={"X-GM-Token": "admin-fixture"})
        self.assertEqual(response.status_code, 200)
        for secret in ("私有", "secret-key", "甲乙丙", "voice-only", "alice"):
            self.assertNotIn(secret, response.text)
        rows = response.json()["usage"]
        self.assertEqual(len(rows), 3)
        observed = {(r["kind"], r["unit_price"]): r for r in rows}
        tts = observed["tts", 5]
        self.assertEqual(
            (tts["attempts"], tts["succeeded"], tts["duration_ms"], tts["input_chars"]),
            (2, 1, 600, 5),
        )
        self.assertAlmostEqual(tts["estimated_cost"], 5 * 5 / 1_000_000)
        self.assertIsNone(observed["tts", None]["estimated_cost"])
        asr = observed["asr", 0.6]
        self.assertEqual((asr["duration_ms"], asr["succeeded"], asr["currency"]), (1000, 1, "CNY"))
        self.assertAlmostEqual(asr["estimated_cost"], 0.01)

    async def test_disabling_voice_and_expiry_cannot_revive_stale_scheduled_audio(self):
        day, _ = self.c.state_domain.local_date_hour(time.time())
        diary = next(e for e in self.config.scheduled_events if e["kind"] == "diary")
        await self.c.system_repo.set_sys_cache(
            f"daily_diary:{self.cid}",
            json.dumps(dict(date=day, ready=True, text="日记文字", evidence=[])),
        )
        self.c.feishu.upload_audio = AsyncMock(side_effect=["old", "new"])
        with patch(
            "dafeiyu.services.delivery.synthesize", AsyncMock(return_value=(b"opus", 1000))
        ) as tts:
            job = await self.scheduled._load(self.cid, "diary", day)
            await self.scheduled._prepare(self.cid, diary, day, job)
            self.assertEqual(job["audio"]["file_key"], "old")
            self.delivery.config = self.scheduled.config = replace(
                self.config, tts_model="", tts_voice=""
            )
            await self.scheduled.speak(self.cid, CHAT, diary, day, mark_date=False)
            self.assertNotIn("old", str(self.c.feishu.calls[-1]))
            self.assertNotIn("audio", await self.scheduled._load(self.cid, "diary", day))
            with self.c.db.connect() as conn:
                conn.execute("UPDATE sys_cache SET expires_at=1 WHERE key GLOB 'voice:*'")
            self.delivery.config = self.scheduled.config = self.config
            await self.scheduled.speak(self.cid, CHAT, diary, day)
            self.assertEqual(tts.await_count, 2)
            self.assertEqual(self.c.feishu.calls[-1][2]["body"]["elements"][-1]["file_key"], "new")

    async def test_transient_reply_skips_optional_meme_review_and_future_model_history(self):
        await self.delivery.send(
            self.cid,
            CHAT,
            "仅限当轮的答案",
            reply_to="attachment-question",
            transient_media=True,
            meme_user_text="我下班了",
            mode="normal",
        )
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))
        self.assertFalse(self.c.llm.calls)
        self.assertEqual(sum(c[0] == "reply" for c in self.c.feishu.calls), 1)
        history, _ = await self.c.conversation_repo.load_conversation_context(self.cid)
        self.assertNotIn("仅限当轮的答案", str(history))

    async def test_disable_during_paid_narration_discards_old_audio_before_upload(self):
        async def synth(*_):
            await self.c.conversation_repo.set_group_enabled(self.cid, False)
            await self.c.conversation_repo.set_group_enabled(self.cid, True)
            return b"sample", 600

        with patch("dafeiyu.services.delivery.synthesize", side_effect=synth):
            audio = await self.delivery.narration(self.cid, "只读这一段")
        self.assertIsNone(audio)
        self.c.feishu.upload_audio.assert_not_awaited()
        (usage,) = await self.delivery.voice_usage(self.cid)
        self.assertEqual(usage["attempts"], 1)
        self.assertEqual(usage["succeeded"], 1)

    async def test_audio_source_refusal_direct_and_fetched_and_single_request_scope(self):
        incoming = self.incoming
        self.c.feishu.download_file = AsyncMock(return_value=b"compressed")
        self.c.feishu.recognize_audio = AsyncMock(return_value="这是第一条音频")
        blocked = {"file_key": "original", "text": "请勿转写这条语音"}
        direct = await incoming.parse(event(blocked, message_type="audio", message_id="direct"))
        self.assertFalse(direct.media_source_id)
        self.c.feishu.get_message = AsyncMock(
            return_value={
                "message_id": "remote",
                "chat_id": CHAT,
                "sender": {"sender_type": "user"},
                "msg_type": "audio",
                "body": {"content": json.dumps(blocked)},
            }
        )
        ref = await incoming.parse(quote("read", "听一下语音", parent="remote"))
        self.assertFalse(ref.media_source_id)
        await incoming.parse(
            event(
                {"file_key": "available"}, message_type="audio", message_id="other", mention=False
            )
        )
        await incoming.parse(quote("refusal", "不用听这条语音", parent="other"))
        self.c.feishu.download_file.assert_not_awaited()
        self.c.feishu.recognize_audio.assert_not_awaited()
        with patch("dafeiyu.services.incoming.decode_pcm", AsyncMock(return_value=b"x" * 32000)):
            item = await incoming.parse(quote("consent", "现在帮我转写", parent="other"))
        self.assertIn("第一条音频", item.text)
        self.assertNotIn("第一条音频", item.persisted_text)
        self.assertEqual(item.media_source_id, "other")
        self.c.feishu.download_file.assert_awaited_once()
        self.c.feishu.recognize_audio.assert_awaited_once()

    async def test_explicit_text_overrides_initial_voice_request(self):
        item = await self.incoming.parse(event("@_bot 念给我听，算了，还是打字吧"))
        self.assertFalse(item.voice_requested)
