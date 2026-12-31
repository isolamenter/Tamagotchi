from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time

from dafeiyu.config import AppConfig
from dafeiyu.domain.feishu_content import outgoing_text
from dafeiyu.domain.meme import MEME_SELECTION_SCHEMA
from dafeiyu.integrations.feishu_client import DeliveryRejected, FeishuClient, receipt_id
from dafeiyu.integrations.llm_client import LLMClient
from dafeiyu.integrations.voice import spoken_text, synthesize
from dafeiyu.repositories.conversation_repo import ConversationRepository
from dafeiyu.repositories.feishu_records import identifier
from dafeiyu.repositories.message_repo import MessageRepository
from dafeiyu.repositories.sticker_repo import TEACHING, WITHDRAW, StickerRepository
from dafeiyu.repositories.system_repo import SystemRepository
from dafeiyu.repositories.voice_usage import measure_voice, usage_for_group
from dafeiyu.runtime import RuntimeState

log = logging.getLogger("dafeiyu")
NARRATION_TIMEOUT_SEC = 12


class DeliveryService:
    """Successful bot deliveries enter the same history, regardless of their trigger."""

    def __init__(
        self,
        config: AppConfig,
        runtime: RuntimeState,
        conversations: ConversationRepository,
        messages: MessageRepository,
        feishu: FeishuClient,
        llm: LLMClient,
        reflection,
    ):
        self.config, self.runtime = config, runtime
        self.conversations, self.messages, self.feishu = conversations, messages, feishu
        self.reflection = reflection
        self.llm = llm
        self._image_keys: dict[str, str] = {}

        self.system = SystemRepository(conversations.db)
        self.stickers = StickerRepository(conversations.db)

    def _voice_key(self, cid, text, version):
        return identifier(cid, version, text, self.config.tts_model, self.config.tts_voice)

    async def voice_usage(self, cid: int, days: int = 7) -> list[dict]:
        return await usage_for_group(self.conversations.db, self.config, cid, days)

    async def narration(
        self,
        cid: int,
        text: str,
        *,
        visibility_revision: int | None = None,
    ) -> dict | None:
        """Prepare one reusable clip outside the scheduled sender's lock."""
        if not self.config.tts_model or not self.config.tts_voice or not shutil.which("ffmpeg"):
            return None
        utterance = spoken_text(text)
        if not utterance or not await self.conversations.is_active_group(cid):
            return None
        version = await self.messages.visibility_revision(cid)
        if visibility_revision is not None and version != visibility_revision:
            return None
        fingerprint = self._voice_key(cid, text, version)
        try:
            async with asyncio.timeout(NARRATION_TIMEOUT_SEC):
                cached = await self.system.get_sys_cache(f"voice:{cid}:{fingerprint}")
                await self.messages.check_inputs(cid, version, public=True)
                if cached:
                    return json.loads(cached)
                async with measure_voice(
                    self.conversations.db, self.config, cid, "tts", chars=len(utterance)
                ) as usage:
                    opus, duration = await synthesize(
                        self.llm.client, self.config.tts_model, self.config.tts_voice, utterance
                    )
                    usage.update(success=True, duration_ms=duration)
                await self.messages.check_inputs(cid, version, public=True)
                file_key = await self.feishu.upload_audio(opus, duration)
                if file_key:
                    await self.messages.check_inputs(cid, version, public=True)
                    result = dict(file_key=file_key, duration=duration, fingerprint=fingerprint)
                    await self.system.set_sys_cache(
                        f"voice:{cid}:{fingerprint}", json.dumps(result), 86400
                    )
                    return result
        except DeliveryRejected:
            return None
        except Exception as exc:
            log.warning("narration unavailable: %s", type(exc).__name__)
        return None

    @staticmethod
    def _card(text, image_key, audio):
        # Render user-influenced prose literally, including any angle-bracket commands.
        elements = [{"tag": "div", "text": {"tag": "plain_text", "content": text}}]
        if image_key:
            elements.append(
                {
                    "tag": "img",
                    "img_key": image_key,
                    "alt": {"tag": "plain_text", "content": "梦境插图"},
                }
            )
        if not audio:
            return {"config": {"wide_screen_mode": True}, "elements": elements}
        elements.extend(
            [
                {
                    "tag": "div",
                    "text": {"tag": "plain_text", "content": "听大肥鱼朗读 · AI 合成语音"},
                },
                {"tag": "audio", "file_key": audio["file_key"], "audio_id": "narration"},
            ]
        )
        return {
            "schema": "2.0",
            "config": {"enable_forward": False, "update_multi": True},
            "body": {"elements": elements},
        }

    async def _sticker(self, cid, sticker_id):
        return next((row for row in await self.stickers.list(cid) if row["id"] == sticker_id), None)

    async def _send_meme(
        self, cid, chat_id, tag, stale, *, linked_id, thread_parent="", visibility_revision=None
    ) -> bool:
        scene = self.config.meme_catalog.scenes.get(tag)
        sticker_id = tag.removeprefix("sticker_") if tag.startswith("sticker_") else ""
        if not sticker_id and (scene is None or not scene["enabled"]):
            return False
        try:
            if stale() or not await self.conversations.is_active_group(cid, chat_id):
                return False
            if sticker_id:
                found = await self._sticker(cid, sticker_id)
                if not found:
                    return False
                key = found["file_key"]
            else:
                key = self._image_keys.get(tag)
                if not key:
                    path = self.config.memes_dir / scene["image"]
                    key = await self.feishu.upload_image(await asyncio.to_thread(path.read_bytes))
                    if not key:
                        return False
                    self._image_keys[tag] = key
            uid = await self.messages.begin_delivery(
                cid,
                "sticker" if sticker_id else "image",
                thread_parent,
                source="direct",
                linked_id=linked_id,
                visibility_revision=visibility_revision,
            )
            if stale():
                await self.messages.reject_delivery(uid)
                return False
            try:
                sender = self.feishu.send_sticker if sticker_id else self.feishu.send_image
                platform_id = receipt_id(
                    await sender(chat_id, key, uuid=uid, thread_parent=thread_parent)
                )
            except Exception as exc:
                # Ambiguous deliveries are not retried. Bad keys are never reused.
                if self._image_keys.get(tag) == key:
                    self._image_keys.pop(tag)
                if isinstance(exc, DeliveryRejected):
                    await self.messages.reject_delivery(uid)
                    if sticker_id:
                        await self.stickers.disable(cid, sticker_id)
                raise
            await self.messages.finish_delivery(uid, platform_id, linked_id)
            return True
        except Exception as exc:
            log.warning("meme delivery failed: %s", type(exc).__name__)
            return False

    async def _select_meme(
        self, cid: int, user: str, reply: str, version: int | None
    ) -> tuple[str, str, str]:
        try:
            prompt = self.config.meme_catalog.selection_messages(user, reply)
            stickers = await self.stickers.list(cid, expected_revision=version)
            tags = {"sticker_" + row["id"]: row["label"] for row in stickers[:12]}
            if tags:
                payload = json.loads(prompt[1]["content"])
                payload["群内贴纸"] = tags
                prompt[1]["content"] = json.dumps(payload, ensure_ascii=False)
                prompt[0]["content"] += (
                    "也可选择本群贴纸标签，未看过图片，只参考已学习的用法。"
                    "仅限轻松闲聊，认真答疑、倾诉、敏感内容、教学、转述、纠正或有冒犯风险时禁用。"
                )
            raw = await asyncio.wait_for(
                self.llm.chat_json(
                    prompt,
                    max_tokens=256,
                    decision=True,
                    temperature=0,
                    response_schema=MEME_SELECTION_SCHEMA,
                    prompt_cache_key="dafeiyu:meme",
                ),
                timeout=self.config.meme_review_timeout_sec,
            )
            tag, evidence, reason = self.config.meme_catalog.parse_selection(raw, user, reply)
            if tag in tags and reason == "disabled_tag" and evidence.strip() and evidence in user:
                return tag, evidence, ""
            return tag, evidence, reason
        except TimeoutError:
            return "", "", "selection_timeout"
        except Exception as exc:
            log.warning("meme selection failed: %s", type(exc).__name__)
            return "", "", "selection_failed"

    async def _maybe_send_meme(
        self,
        conversation_id: int,
        chat_id: str,
        message_id: int,
        text: str,
        source: str,
        mode: str,
        user_text: str,
        revision: int,
        observer_revision: int,
        thread_parent: str = "",
        visibility_revision: int | None = None,
    ) -> None:
        if source != "direct" or mode not in {"reaction", "normal"}:
            return
        if (
            not user_text.strip()
            or self.config.meme_catalog.opted_out(user_text)
            or TEACHING.fullmatch(user_text)
            or WITHDRAW.fullmatch(user_text)
            or any(s in user_text for s in ("纯文字", "不要贴纸", "别发贴纸", "不发贴纸"))
        ):
            return

        def stale():
            return (
                self.runtime.stale(conversation_id, revision)
                or self.runtime.observer_revision.get(conversation_id, 0) != observer_revision
            )

        if stale():
            return
        tag, _evidence, reason = await self._select_meme(
            conversation_id, user_text, text, visibility_revision
        )
        if stale():
            return
        if not reason:
            if await self._send_meme(
                conversation_id,
                chat_id,
                tag,
                stale,
                linked_id=message_id,
                thread_parent=thread_parent,
                visibility_revision=visibility_revision,
            ):
                await self.messages.set_meme_tag(message_id, tag)
            else:
                reason = "send_failed"
        log.info(
            "meme decision conversation=%d tag=%s result=%s",
            conversation_id,
            tag if tag in self.config.meme_catalog.scenes else "none",
            reason or "sent",
        )

    async def send(
        self,
        conversation_id: int,
        chat_id: str,
        text: str,
        *,
        reply_to: str = "",
        thread_id: str = "",
        batch_ids: tuple[str, ...] = (),
        refs: tuple[int | str, ...] = (),
        transient_media: bool = False,
        visibility_revision: int | None = None,
        voice_requested: bool = False,
        audio: dict | None = None,
        source: str = "direct",
        mode: str = "",
        meme_user_text: str = "",
        proactive_answered: bool = False,
        example_ids: frozenset[str] = frozenset(),
        image_key: str = "",
        as_card: bool = False,
        used_intentions: tuple[str, ...] = (),
        reflection_version: int | None = None,
    ) -> int:
        if not text.strip():
            raise ValueError("Cannot send an empty reply")
        if not await self.conversations.is_active_group(conversation_id, chat_id):
            if used_intentions:
                raise ValueError("reflection unavailable in inactive group")
            raise DeliveryRejected("inactive group")
        current = await self.messages.visibility_revision(conversation_id)
        if visibility_revision is not None and current != visibility_revision:
            raise DeliveryRejected("visibility changed before send")
        if source in {"dream", "diary", "proactive"}:
            await self.messages.check_inputs(conversation_id, current, public=True)
        # A one-turn file or transcript must not be exposed to optional meme review.
        if transient_media:
            meme_user_text = ""
        if source == "direct" and voice_requested and reply_to and len(text) <= 220:
            audio = await self.narration(conversation_id, text, visibility_revision=current)
        if audio and (
            not self.config.tts_model
            or not self.config.tts_voice
            or audio.get("fingerprint") != self._voice_key(conversation_id, text, current)
        ):
            audio = None
        as_card = as_card or bool(audio and source in {"dream", "diary"})
        kind = "interactive" if as_card else ("audio" if audio else outgoing_text(text)[0])
        sticker = None
        if (
            source == "direct"
            and reply_to
            and mode in {"reaction", "normal"}
            and not (used_intentions or audio or as_card or voice_requested)
            and not self.config.meme_catalog.opted_out(meme_user_text)
            and re.search(r"(?:^|[，。！,;；\s])(?:请)?只(?:发|回)(?:一张|个)?贴纸", meme_user_text)
        ):
            # A specifically requested sticker can stand alone. Do not run another
            # selector, append the unsent draft, or substitute a PNG on failure.
            tag, _, reason = await self._select_meme(conversation_id, meme_user_text, text, current)
            meme_user_text = ""
            if not reason and tag.startswith("sticker_"):
                sticker = await self._sticker(conversation_id, tag.removeprefix("sticker_"))
                if sticker:
                    kind, text = "sticker", "【回了一张本群贴纸】"
        self.runtime.advance_dialogue(conversation_id)
        revision = self.runtime.dialogue_revision[conversation_id]
        observed = self.runtime.observer_revision.get(conversation_id, 0)
        if used_intentions:
            await self.reflection.record(
                conversation_id, used_intentions, "uncertain", version=reflection_version
            )
        elif reflection_version is not None and not await self.reflection.check_version(
            conversation_id, reflection_version
        ):
            raise DeliveryRejected("reflection changed before send")
        uid = ""
        refs = tuple(
            dict.fromkeys([*refs, *(key for key in used_intentions if key.startswith("CN"))])
        )
        try:
            uid = await self.messages.begin_delivery(
                conversation_id,
                kind,
                reply_to,
                source=source,
                batch_ids=batch_ids,
                refs=refs,
                visibility_revision=current,
            )
            check_inputs = (
                bool(used_intentions)
                or reflection_version is not None
                or source in {"dream", "diary", "proactive"}
            )
            if check_inputs and (
                self.runtime.input_pending(conversation_id, chat_id)
                or self.runtime.stale(conversation_id, revision)
                or observed != self.runtime.observer_revision.get(conversation_id, 0)
            ):
                raise DeliveryRejected("conversation changed before send")
            if as_card:
                source_message_id = await self.feishu.send_card(
                    chat_id, self._card(text, image_key, audio), uuid=uid
                )
            elif sticker:
                if sticker != await self._sticker(conversation_id, sticker["id"]):
                    raise DeliveryRejected("sticker unavailable")
                try:
                    source_message_id = await self.feishu.send_sticker(
                        chat_id,
                        sticker["file_key"],
                        uuid=uid,
                        reply_to=reply_to,
                        thread_parent=reply_to if thread_id else "",
                    )
                except DeliveryRejected:
                    await self.stickers.disable(conversation_id, sticker["id"])
                    raise
            elif audio:
                source_message_id = await self.feishu.reply_audio(
                    reply_to, audio["file_key"], uuid=uid, reply_in_thread=bool(thread_id)
                )
            elif reply_to:
                source_message_id = await self.feishu.reply_text(
                    reply_to, text, uuid=uid, reply_in_thread=bool(thread_id)
                )
            else:
                source_message_id = await self.feishu.send_text(chat_id, text, uuid=uid)
            source_message_id = receipt_id(source_message_id)
        except DeliveryRejected:
            if uid:
                await self.messages.reject_delivery(uid)
            if used_intentions:
                await self.reflection.record(conversation_id, used_intentions, "rejected")
            raise
        await self.messages.finish_delivery(uid, source_message_id)
        if as_card:
            await self.messages.record_published_card(
                conversation_id, source_message_id, text, image_key
            )
            if audio:
                await self.system.set_sys_cache(
                    f"narration:{conversation_id}:{source_message_id}",
                    json.dumps(dict(file_key=audio["file_key"], duration=audio["duration"])),
                )
        message_id = await self.messages.append_message(
            conversation_id,
            "assistant",
            text,
            source=source,
            reply_mode=mode,
            source_message_id=source_message_id,
            parent_id=reply_to,
            thread_id=thread_id,
            refs=refs,
            transient_media=transient_media,
            content_kind=kind,
            file_key=audio["file_key"]
            if kind == "audio"
            else sticker["file_key"]
            if sticker
            else "",
        )
        await self.messages.finish_delivery(uid, source_message_id, message_id)
        if used_intentions:
            await self.reflection.record(conversation_id, used_intentions, {"sent": message_id})
        self.runtime.record_style_ids(conversation_id, example_ids)
        state = await self.conversations.mutate_state(
            conversation_id,
            lambda s: {
                **s,
                "last_update_ts": time.time(),
                "last_reply_ts": time.time(),
                "last_proactive_answered": True
                if source == "direct" and proactive_answered
                else s["last_proactive_answered"],
            },
        )
        self.runtime.last_bot_ts[conversation_id] = state["last_reply_ts"]
        self.runtime.remember_parent(conversation_id, source_message_id, reply_to)
        if source == "proactive":
            self.runtime.last_interjection_mid[conversation_id] = source_message_id
        elif source in {"diary", "dream"}:
            self.runtime.last_interjection_mid.pop(conversation_id, None)
        if source == "direct" and proactive_answered:
            self.runtime.stats(conversation_id).record_answer(
                conversation_id, state["last_proactive_ts"]
            )
        if meme_user_text and not voice_requested and not audio:
            self.runtime.spawn(
                self._maybe_send_meme(
                    conversation_id,
                    chat_id,
                    message_id,
                    text,
                    source,
                    mode,
                    meme_user_text,
                    revision,
                    observed,
                    source_message_id if thread_id else "",
                    current,
                )
            )
        return message_id

    async def send_image(self, conversation_id: int, chat_id: str, content: bytes) -> str:
        if not await self.conversations.is_active_group(conversation_id, chat_id):
            raise DeliveryRejected("inactive group")
        self.runtime.advance_dialogue(conversation_id)
        image_key = await self.feishu.upload_image(content)
        if not image_key:
            raise RuntimeError("image upload failed")
        if not await self.conversations.is_active_group(conversation_id, chat_id):
            raise DeliveryRejected("inactive group")
        uid = await self.messages.begin_delivery(conversation_id, "image", source="manual")
        try:
            platform_id = receipt_id(await self.feishu.send_image(chat_id, image_key, uuid=uid))
        except DeliveryRejected:
            await self.messages.reject_delivery(uid)
            raise
        await self.messages.finish_delivery(uid, platform_id)
        mid = await self.messages.append_message(
            conversation_id,
            "assistant",
            "【发送了一张图片】",
            source="manual",
            content_kind="image",
            source_message_id=platform_id,
        )
        await self.messages.finish_delivery(uid, platform_id, mid)
        self.runtime.record_style_ids(conversation_id, set())
        await self.conversations.mutate_state(
            conversation_id,
            lambda s: {
                **s,
                "last_update_ts": time.time(),
                "last_reply_ts": time.time(),
            },
        )
        return image_key
