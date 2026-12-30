"""Feishu media requests on synthetic data and local transports. No service calls."""

import asyncio
import base64
import json
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from openai import AsyncOpenAI

from dafeiyu.integrations.feishu_client import DeliveryRejected, FeishuClient
from dafeiyu.integrations.voice import decode_pcm, requests_voice, synthesize
from tests.helpers import container, event, meme_selection


def quote(mid, text, *, sender="alice", parent="sticker", mention=True):
    e = event(text, sender=sender, message_id=mid, mention=mention)
    e["message"]["parent_id"] = parent
    return e


class MediaTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.c = container(str(Path(temp.name) / "media.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.chat = "chat-fixture"
        self.cid = await self.c.conversation_repo.get_or_create_conversation(self.chat)
        self.incoming = self.c.services.incoming
        self.stickers = self.incoming.stickers
        self.delivery = self.c.services.delivery

    async def sticker(self, mid="sticker", *, sender="alice", chat="chat-fixture"):
        value = event(
            {"file_key": "sticker-key"},
            sender=sender,
            message_type="sticker",
            message_id=mid,
            mention=False,
        )
        value["message"]["chat_id"] = chat
        return await self.incoming.parse(value)

    async def test_post_uses_one_version_preserves_indented_code_and_links(self):
        e = event({"content": [[{"tag": "text", "text": "legacy"}]]}, message_type="post")
        e["message"].update(
            thread_id="thread",
            parent_id="parent",
            root_id="root",
            content_v2=json.dumps(
                {
                    "title": "标题",
                    "content": [
                        [{"tag": "at", "user_id": "@_bot"}, {"tag": "text", "text": "看看这段"}],
                        [
                            {
                                "tag": "code_block",
                                "language": "PYTHON",
                                "text": "if n:\n    print(n)",
                            }
                        ],
                        [{"tag": "a", "text": "参考", "href": "https://example.invalid/code"}],
                        [{"tag": "img", "image_key": "key"}, {"tag": "text", "text": "最后"}],
                    ],
                }
            ),
        )
        item = await self.incoming.parse(e)
        self.assertEqual(
            (item.root_id, item.parent_id, item.thread_id), ("root", "parent", "thread")
        )
        self.assertNotIn("legacy", item.text)
        self.assertNotIn("@_bot", item.text)
        self.assertIn("标题\n看看这段", item.text)
        self.assertIn("PYTHON\nif n:\n    print(n)", item.text)
        self.assertIn("[参考](https://example.invalid/code)", item.text)
        self.assertLess(item.text.index("蓝色的玩具"), item.text.index("最后"))
        self.assertNotIn("蓝色的玩具", item.evidence_text)
        only = await self.incoming.parse(
            event({"content": [[{"tag": "code_block", "text": "print(1)"}]]}, message_type="post")
        )
        self.assertFalse(only.fallback)
        self.assertIn("print(1)", only.text)

    async def test_share_and_attachments_do_not_become_facts(self):
        vote = await self.incoming.parse(
            event({"topic": "去哪", "options": ["北京", "上海"]}, message_type="vote")
        )
        self.assertIn("去哪", vote.text)
        self.assertNotIn("上海", vote.text)
        self.assertFalse(vote.evidence_text)
        get = self.c.feishu.download_file = AsyncMock(return_value="我叫小明".encode())
        await self.incoming.parse(
            event(
                {"file_key": "key", "file_name": "a.txt"},
                message_type="file",
                message_id="file",
                mention=False,
            )
        )
        get.assert_not_awaited()
        item = await self.incoming.parse(quote("req", "看看文件", parent="file"))
        self.assertIn("我叫小明", item.text)
        self.assertEqual(item.evidence_text, "看看文件")
        get.assert_awaited_once_with("file", "key", 128 * 1024)

    async def test_sticker_teaching_withdrawal_and_isolation(self):
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        await self.sticker()
        await self.sticker(mid="other-sticker", chat="other")
        await self.incoming.parse(quote("teach", "@_bot 这张在我们群表示今天打烊"))
        known = await self.stickers.list(self.cid)
        self.assertEqual([m["label"] for m in known], ["今天打烊"])
        self.assertFalse(await self.stickers.list(other))
        await self.incoming.parse(quote("other", "撤回贴纸教学", sender="bob"))
        self.assertEqual(await self.stickers.list(self.cid), known)
        await self.incoming.parse(quote("mine", "撤回贴纸教学", parent="teach"))
        self.assertFalse(await self.stickers.list(self.cid))
        unclear = await self.incoming.parse(event("这张是收工", message_id="unknown"))
        self.assertEqual(unclear.fallback, "sticker_reference")

    async def test_sticker_induction_needs_independent_uses_and_stops_on_conflict(self):
        for n, user, meaning, expected in [
            (1, "alice", "打烊", False),
            (2, "alice", "打烊", False),
            (3, "bob", "打烊", True),
            (4, "cathy", "开店", False),
        ]:
            await self.sticker(f"s{n}", sender=user)
            await self.incoming.parse(
                quote(f"t{n}", meaning, parent=f"s{n}", sender=user, mention=False)
            )
            self.assertEqual(bool(await self.stickers.list(self.cid)), expected)
        await self.incoming.parse(quote("clarify", "更正，这张是打烊", parent="s1"))
        self.assertTrue(await self.stickers.list(self.cid))
        await self.c.system_repo.set_sys_cache("recall:chat-fixture:clarify", "1")
        self.assertFalse(await self.stickers.list(self.cid))
        self.assertFalse(self.c.llm.calls)

    async def test_selection_shares_review_and_does_not_stack_images(self):
        await self.sticker()
        await self.incoming.parse(quote("t", "这张是打烊"))
        (choice,) = await self.stickers.list(self.cid)
        tag = "sticker_" + choice["id"]
        self.c.feishu.send_sticker = AsyncMock(return_value="sticker-result")
        self.c.llm.meme_responses.append(meme_selection(tag, "打烊"))
        await self.delivery.send(
            self.cid,
            self.chat,
            "收工！",
            reply_to="req",
            mode="reaction",
            meme_user_text="打烊",
            thread_id="th",
        )
        await asyncio.gather(*self.c.runtime.background_tasks)
        self.c.feishu.send_sticker.assert_awaited_once()
        self.assertEqual(
            self.c.feishu.send_sticker.await_args.kwargs["thread_parent"],
            self.c.feishu.calls[-1][0] + "-message-" + str(len(self.c.feishu.calls)),
        )
        self.assertFalse(any(c[0] == "image" for c in self.c.feishu.calls))
        self.assertEqual(len(self.c.llm.calls), 1)
        self.assertNotIn("sticker-key", str(self.c.llm.calls))
        rows = await self.c.message_repo.recent_messages(self.cid, 10)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["meme_tag"], tag)
        self.assertTrue(await self.stickers.disable(self.cid, choice["id"]))
        self.assertFalse(await self.stickers.list(self.cid))

    async def test_matching_adjacent_uses_require_same_speaker_and_distinct_occurrences(self):
        for i, user, sticker_user, expected in [
            (1, "alice", "bob", False),
            (2, "alice", "alice", False),
            (3, "alice", "alice", False),
            (4, "bob", "bob", True),
        ]:
            await self.c.message_repo.append_message(
                self.cid, "user", "收工", sender_open_id=user, source_message_id=f"u{i}"
            )
            await self.sticker(f"adjacent{i}", sender=sticker_user)
            self.assertEqual(bool(await self.stickers.list(self.cid)), expected)

    async def test_sticker_only_request_sends_one_reply_and_never_records_unsent_draft(self):
        await self.sticker()
        await self.incoming.parse(quote("t", "这张是打烊"))
        (choice,) = await self.stickers.list(self.cid)
        self.c.feishu.send_sticker = AsyncMock(return_value="sticker-result")
        self.c.llm.meme_responses.append(meme_selection("sticker_" + choice["id"], "打烊"))
        await self.delivery.send(
            self.cid,
            self.chat,
            "没发出的正文",
            reply_to="req",
            mode="reaction",
            meme_user_text="今天打烊，只回贴纸",
        )
        self.c.feishu.send_sticker.assert_awaited_once()
        self.assertFalse(any(c[0] in {"reply", "text", "image"} for c in self.c.feishu.calls))
        (row,) = await self.c.message_repo.recent_messages(self.cid, 10)
        self.assertEqual(row["content_kind"], "sticker")
        self.assertEqual(row["source_message_id"], "sticker-result")
        self.assertNotIn("没发出的正文", row["content"])

    async def test_withdrawal_cannot_erase_another_teaching_or_undo_gm_disable(self):
        await self.sticker()
        await self.incoming.parse(quote("t1", "这张是打烊"))
        await self.incoming.parse(quote("t2", "更正，这张是开店", sender="bob"))
        self.assertFalse(await self.stickers.list(self.cid))
        await self.incoming.parse(quote("t3", "撤回我的教学", sender="bob"))
        (row,) = await self.stickers.list(self.cid)
        self.assertEqual(row["label"], "打烊")
        await self.stickers.disable(self.cid, row["id"])
        await self.incoming.parse(quote("t4", "更正，这张是打烊"))
        self.assertFalse(await self.stickers.list(self.cid))

    async def test_recalled_audio_never_returns_a_late_transcript(self):
        self.incoming.context.config = replace(self.c.config, feishu_asr_enabled=True)
        self.c.feishu.download_file = AsyncMock(return_value=b"compressed")

        async def recognize(pcm):
            await self.c.system_repo.set_sys_cache("recall:chat-fixture:voice", "1")
            return "撤回的声音"

        self.c.feishu.recognize_audio = recognize
        await self.incoming.parse(
            event({"file_key": "f"}, message_type="audio", message_id="voice", mention=False)
        )
        with patch("dafeiyu.services.incoming.decode_pcm", AsyncMock(return_value=b"decoded")):
            self.assertIsNone(await self.incoming.parse(quote("req", "帮我转写", parent="voice")))

    async def test_audio_scope_and_evidence(self):
        self.incoming.context.config = replace(self.c.config, feishu_asr_enabled=True)
        self.c.feishu.download_file = AsyncMock(return_value=b"compressed")
        self.c.feishu.recognize_audio = AsyncMock(return_value="我周五不在")
        audio = event(
            {"file_key": "f", "duration": 1000},
            message_id="voice",
            message_type="audio",
            mention=False,
        )
        await self.incoming.parse(audio)
        self.c.feishu.download_file.assert_not_awaited()
        with patch("dafeiyu.services.incoming.decode_pcm", AsyncMock(return_value=b"decoded")):
            item = await self.incoming.parse(quote("req", "帮我转写", parent="voice"))
        self.c.feishu.recognize_audio.assert_awaited_once_with(b"decoded")
        self.assertEqual(item.evidence_text, "帮我转写")
        self.assertIn("我周五不在", item.text)
        self.assertIn("可能听错", item.text)
        self.assertFalse(item.voice_requested)
        item = await self.incoming.parse(
            event({"file_key": "f", "duration": 60000}, message_type="audio")
        )
        self.assertEqual(item.fallback, "audio")
        self.c.feishu.download_file.assert_awaited_once()

    async def test_narration_cache_and_publication(self):
        self.delivery.config = replace(self.c.config, tts_model="fixture", tts_voice="voice")
        self.delivery.llm.client = object()
        self.c.feishu.upload_audio = AsyncMock(return_value="audio-key")
        text = "梦里买了一罐朝霞。"
        with (
            patch("dafeiyu.services.delivery.shutil.which", return_value="/fixture/ffmpeg"),
            patch(
                "dafeiyu.services.delivery.synthesize", AsyncMock(return_value=(b"opus", 1199))
            ) as tts,
        ):
            prepared = await self.delivery.narration(self.cid, text)
            self.assertEqual(prepared, await self.delivery.narration(self.cid, text))
            tts.assert_awaited_once()
        self.c.feishu.upload_audio.assert_awaited_once_with(b"opus", 1199)
        await self.delivery.send(
            self.cid, self.chat, text, source="dream", image_key="image-key", audio=prepared
        )
        (card,) = self.c.feishu.calls
        self.assertEqual(card[2]["schema"], "2.0")
        self.assertFalse(card[2]["config"]["enable_forward"])
        elements = card[2]["body"]["elements"]
        self.assertEqual(elements[0]["text"]["content"], text)
        self.assertEqual(elements[1]["img_key"], "image-key")
        self.assertEqual(elements[-1]["file_key"], "audio-key")
        cache = await self.c.system_repo.get_sys_cache(f"narration:{self.cid}:card-message")
        self.assertEqual(json.loads(cache), {"file_key": "audio-key", "duration": 1199})
        self.assertEqual(len(await self.c.message_repo.recent_messages(self.cid, 10)), 1)
        await self.delivery.send(
            self.cid, self.chat, "更新的正文", source="diary", as_card=True, audio=prepared
        )
        self.assertNotIn("audio-key", str(self.c.feishu.calls[-1]))

    async def test_tts_timeout_keeps_text_but_uncertain_send_never_replays(self):
        self.assertTrue(requests_voice("念给我听"))
        self.assertFalse(requests_voice("请不要念给我听"))
        self.assertFalse(requests_voice("她说念给我听"))
        self.delivery.config = replace(self.c.config, tts_model="fixture", tts_voice="voice")
        self.delivery.llm.client = object()
        self.c.feishu.upload_audio = AsyncMock(return_value="audio-key")
        self.c.feishu.reply_audio = AsyncMock(side_effect=TimeoutError)
        with (
            patch("dafeiyu.services.delivery.shutil.which", return_value="/fixture/ffmpeg"),
            patch(
                "dafeiyu.services.delivery.synthesize",
                AsyncMock(side_effect=[TimeoutError(), (b"opus", 1100)]),
            ),
        ):
            await self.delivery.send(
                self.cid, self.chat, "第一段", reply_to="q1", voice_requested=True
            )
            with self.assertRaises(TimeoutError):
                await self.delivery.send(
                    self.cid, self.chat, "第二段", reply_to="q2", voice_requested=True
                )
            with self.assertRaises(DeliveryRejected):
                await self.delivery.send(self.cid, self.chat, "同一回复", reply_to="q2")
        self.c.feishu.reply_audio.assert_awaited_once()
        self.assertEqual(self.c.feishu.calls, [("reply", "q1", "第一段")])

    async def test_client_real_request_shapes(self):
        client = FeishuClient(self.c.config, self.c.system_repo, self.c.runtime)
        self.addAsyncCleanup(client.close)
        await client.http.aclose()
        client.get_tenant_access_token = AsyncMock(return_value="token")
        sent = []

        def transport(request):
            sent.append(request)
            if "/resources/" in request.url.path:
                return httpx.Response(200, content=b"x" * 8)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "message_id": "sent",
                        "is_in_chat": True,
                        "file_key": "opus-key",
                        "recognition_text": "识别结果",
                        "items": [{"message_id": "m", "chat_id": "other", "deleted": False}],
                    },
                },
            )

        client.http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        self.assertTrue(await client.is_in_chat(self.chat))
        self.assertIsNone(await client.get_message(self.chat, "m"))
        self.assertIsNone(await client.download_file("q", "file", 7))
        self.assertEqual(sent[-1].url.params["type"], "file")
        self.assertEqual(await client.recognize_audio(b"pcm!"), "识别结果")
        data = json.loads(sent[-1].content)
        self.assertEqual(len(data["config"]["file_id"]), 16)
        self.assertEqual(data["config"]["engine_type"], "16k_auto")
        self.assertEqual(base64.b64decode(data["speech"]["speech"]), b"pcm!")
        self.assertEqual(await client.upload_audio(b"OggS...OpusHead", 1050), "opus-key")
        self.assertIn(b"1050", sent[-1].content)
        await client.reply_audio("m", "opus-key", uuid="uid", reply_in_thread=True)
        data = json.loads(sent[-1].content)
        self.assertTrue(sent[-1].url.path.endswith("/messages/m/reply"))
        self.assertEqual(data["msg_type"], "audio")
        self.assertTrue(data["reply_in_thread"])
        self.assertEqual(data["uuid"], "uid")
        await client.send_sticker("chat", "sticker-key", uuid="uid2")
        data = json.loads(sent[-1].content)
        self.assertEqual(data["msg_type"], "sticker")
        self.assertEqual(json.loads(data["content"]), {"file_key": "sticker-key"})
        await client.reply_text(
            "m", '<at user_id="all"></at>\n```go\nfunc main(){}\n```', uuid="uid3"
        )
        data = json.loads(sent[-1].content)
        self.assertNotIn("reply_in_thread", data)
        self.assertEqual(data["msg_type"], "post")
        self.assertNotIn("<at ", data["content"])
        await client.send_card("chat", {"schema": "2.0"}, uuid="uid4")
        self.assertEqual(json.loads(sent[-1].content)["uuid"], "uid4")
        client.http.request = AsyncMock(return_value=httpx.Response(502, json={"code": 500}))
        with self.assertRaises(RuntimeError) as caught:
            await client.send_text("chat", "文本", uuid="uid5")
        self.assertNotIsInstance(caught.exception, DeliveryRejected)

    @unittest.skipUnless(shutil.which("ffmpeg"), "语音功能需 ffmpeg")
    async def test_synthetic_ogg_decodes_and_sdk_streams_without_live_credentials(self):
        opus = await asyncio.to_thread(
            subprocess.check_output,
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=16000:cl=mono",
                "-t",
                "0.25",
                "-c:a",
                "libopus",
                "-f",
                "ogg",
                "pipe:1",
            ],
        )
        self.assertEqual(len(await decode_pcm(opus, 60)), 8000)
        with self.assertRaises(ValueError):
            await decode_pcm(b"not pcm", 60)

        def speech(request):
            self.assertTrue(request.url.path.endswith("/v1/audio/speech"))
            payload = json.loads(request.content)
            self.assertEqual(payload["response_format"], "opus")
            self.assertEqual(payload["input"], "朗读")
            return httpx.Response(200, content=opus)

        client = AsyncOpenAI(
            api_key="fixture",
            base_url="https://example.invalid/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(speech)),
        )
        self.addAsyncCleanup(client.close)
        self.assertEqual(await synthesize(client, "fixture", "voice", "朗读"), (opus, 250))
