"""Regression probes for the current checkout, using test doubles and temporary databases only."""

import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.repositories.house_repo import HouseRepository
from dafeiyu.services.feishu_events import RECALL, RECEIVE
from tests.helpers import container, event

CHAT = "chat-fixture"
TENANT = "tenant-fixture"


def quote(mid, text, parent):
    payload = event("@_bot " + text, message_id=mid)
    payload["message"]["parent_id"] = parent
    return payload


def header(kind, event_id):
    return dict(
        event_id=event_id,
        event_type=kind,
        app_id="fixture",
        tenant_key=TENANT,
        create_time=str(int(time.time() * 1000)),
    )


class ExpressionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        # Wait for background acknowledgements and sticker selection before
        # the temporary WAL directory is removed.
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.c = container(self.path / "media.db")
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache(f"tenant:{CHAT}", TENANT)

    async def test_recalling_file_removes_its_excerpt_from_published_dream_and_history(self):
        cfg = replace(self.c.config, house_url="https://example.invalid", feishu_tenant_key=TENANT)
        house = HouseRepository(self.c.db, cfg)
        marker = "FILE_SYNTHETIC_FOR_TURN_ONLY"
        self.c.feishu.download_file = AsyncMock(return_value=marker.encode())
        events = self.c.services.events
        original = event(
            {"file_key": "filekey", "file_name": "file.txt"},
            message_type="file",
            message_id="file",
            mention=False,
        )
        for mid, payload in [
            ("file", original),
            ("quote", quote("quote", "帮我读一下文件", "file")),
        ]:
            key = await events.accept(header(RECEIVE, mid), payload)
            if key:
                await events.process(key)
        await asyncio.gather(*list(self.c.runtime.background_tasks))
        self.c.feishu.download_file.assert_awaited_once()
        self.assertIn(marker, str(self.c.llm.chat_calls[0]), "the requested excerpt was not read")

        # Echo the marker only if the real default dream pipeline passed it to the writer.
        prior = self.c.llm.chat_json
        dream_saw_excerpt = []

        async def writer(messages, **options):
            if options.get("decision"):
                return await prior(messages, **options)
            supplied = marker in str(messages)
            dream_saw_excerpt.append(supplied)
            return json.dumps(
                dict(
                    reply_mode="normal",
                    reply="梦见了" + (marker if supplied else "月亮"),
                    image_prompt="测试场景",
                ),
                ensure_ascii=False,
            )

        self.c.llm.chat_json = writer
        day, _ = self.c.state_domain.local_date_hour(time.time())
        dream = next(k for k in cfg.scheduled_events if k["kind"] == "dream")
        await self.c.services.scheduled.speak(self.cid, CHAT, dream, day)
        self.assertTrue(dream_saw_excerpt, "expected a default dream model call")
        self.assertTrue(house.book(self.cid, CHAT, "bob")["entries"])
        await events.accept(header(RECALL, "revoke-file"), dict(chat_id=CHAT, message_id="file"))
        entries = house.book(self.cid, CHAT, "bob")["entries"]
        history, _ = await self.c.conversation_repo.load_conversation_context(self.cid)
        self.assertEqual(
            (any(dream_saw_excerpt), marker in str(entries), marker in str(history)),
            (False, False, False),
            "the current-turn attachment reached dream generation and survived recall in house/history",
        )

    async def test_explicit_refusal_does_not_download_or_transcribe_audio(self):
        incoming = self.c.services.incoming
        incoming.context.config = replace(self.c.config, feishu_asr_enabled=True)
        self.c.feishu.download_file = AsyncMock(return_value=b"synthetic")
        self.c.feishu.recognize_audio = AsyncMock(return_value="SYNTHETIC_TRANSCRIPT")
        await incoming.parse(
            event({"file_key": "k"}, message_type="audio", message_id="voice", mention=False)
        )
        self.c.feishu.download_file.assert_not_awaited()
        with patch("dafeiyu.services.incoming.decode_pcm", AsyncMock(return_value=b"decoded")):
            item = await incoming.parse(quote("refusal", "不要转写这条语音，直接忽略", "voice"))
        self.assertEqual(
            (
                self.c.feishu.download_file.await_count,
                self.c.feishu.recognize_audio.await_count,
                "SYNTHETIC_TRANSCRIPT" in (item.text if item else ""),
            ),
            (0, 0, False),
            "a refusal triggered a download, ASR and transcript insertion",
        )

    async def test_late_teaching_cannot_restore_withdrawn_sticker(self):
        incoming = self.c.services.incoming
        await incoming.parse(
            event({"file_key": "f"}, message_type="sticker", message_id="sticker", mention=False)
        )
        now = int(time.time())
        for mid, when, text, enabled in (
            ("first", now - 3, "这张是收工", True),
            ("withdraw", now - 1, "撤回我的教学", False),
            ("late", now - 2, "这张是收工", False),
        ):
            payload = quote(mid, text, "sticker")
            payload["message"]["create_time"] = str(when * 1000)
            await incoming.parse(payload)
            self.assertEqual(
                bool(await incoming.stickers.list(self.cid)),
                enabled,
                f"wrong sticker availability after {mid}",
            )

    async def test_optional_narration_cannot_consume_the_last_publication_seconds(self):
        async def run(c, cid, enabled):
            scheduled = c.services.scheduled
            start = datetime(2026, 10, 29, 11, tzinfo=UTC).timestamp()  # Thursday 19:00 local
            now = start + c.config.scheduled_grace_sec - 5
            config = replace(
                c.config,
                tts_model="fixture" if enabled else "",
                tts_voice="voice" if enabled else "",
            )
            scheduled.config = c.services.delivery.config = config
            c.llm.client = object()

            async def tts(*args):
                nonlocal now
                now += 11
                raise TimeoutError()

            with (
                patch("time.time", side_effect=lambda: now),
                patch("dafeiyu.services.delivery.synthesize", side_effect=tts),
                patch("dafeiyu.services.delivery.shutil.which", return_value="/fixture/ffmpeg"),
            ):
                draft = dict(date="2026-10-29", text="现成的日记", ready=True, evidence=[])
                await c.system_repo.set_sys_cache(f"daily_diary:{cid}", json.dumps(draft))
                _, sent = await scheduled.maybe_publish(cid, CHAT)
                cards = sum(op == "card" for op, *_ in c.feishu.calls)
                status = (await scheduled.status(cid))["diary"]["status"]
                return sent, cards, status

        control = container(self.path / "without-voice.db")
        self.addAsyncCleanup(control.runtime.close)
        other = await control.conversation_repo.get_or_create_conversation(CHAT)
        baseline = await run(control, other, False)
        self.assertEqual(baseline, (True, 1, "sent"))
        self.assertEqual(
            await run(self.c, self.cid, True),
            baseline,
            "late optional narration suppressed the text card",
        )


if __name__ == "__main__":
    unittest.main()
