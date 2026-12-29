from __future__ import annotations

import asyncio
import logging
import time

from dafeiyu.config import AppConfig
from dafeiyu.domain.meme import MEME_SELECTION_SCHEMA
from dafeiyu.integrations.feishu_client import DeliveryRejected, FeishuClient, receipt_id
from dafeiyu.integrations.llm_client import LLMClient
from dafeiyu.repositories.conversation_repo import ConversationRepository
from dafeiyu.repositories.message_repo import MessageRepository
from dafeiyu.runtime import RuntimeState

log = logging.getLogger("dafeiyu")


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

    async def _send_meme(self, chat_id: str, tag: str, stale) -> bool:
        scene = self.config.meme_catalog.scenes.get(tag)
        if scene is None or not scene["enabled"]:
            return False
        try:
            key = self._image_keys.get(tag)
            if not key:
                path = self.config.memes_dir / scene["image"]
                key = await self.feishu.upload_image(await asyncio.to_thread(path.read_bytes))
                if not key:
                    return False
                self._image_keys[tag] = key
            if stale():
                return False
            try:
                await self.feishu.send_image(chat_id, key)
            except Exception:
                # Never resend an ambiguous delivery. Refresh on the next independent use.
                if self._image_keys.get(tag) == key:
                    self._image_keys.pop(tag)
                raise
            return True
        except Exception as exc:
            log.warning("meme delivery failed: %s", type(exc).__name__)
            return False

    async def _select_meme(self, user: str, reply: str) -> tuple[str, str, str]:
        try:
            raw = await asyncio.wait_for(
                self.llm.chat_json(
                    self.config.meme_catalog.selection_messages(user, reply),
                    max_tokens=256,
                    decision=True,
                    temperature=0,
                    response_schema=MEME_SELECTION_SCHEMA,
                    prompt_cache_key="dafeiyu:meme",
                ),
                timeout=self.config.meme_review_timeout_sec,
            )
            return self.config.meme_catalog.parse_selection(raw, user, reply)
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
    ) -> None:
        if source != "direct" or mode not in {"reaction", "normal"}:
            return
        if not user_text.strip() or self.config.meme_catalog.opted_out(user_text):
            return

        def stale():
            return (
                self.runtime.stale(conversation_id, revision)
                or self.runtime.observer_revision.get(conversation_id, 0) != observer_revision
            )

        if stale():
            return
        tag, _evidence, reason = await self._select_meme(user_text, text)
        if stale():
            return
        if not reason:
            if await self._send_meme(chat_id, tag, stale):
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
        try:
            if not await self.conversations.is_active_group(conversation_id, chat_id):
                raise DeliveryRejected("inactive group")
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
                elements = [{"tag": "markdown", "content": text}]
                if image_key:
                    elements.append(
                        {
                            "tag": "img",
                            "img_key": image_key,
                            "alt": {"tag": "plain_text", "content": "梦境插图"},
                        }
                    )
                source_message_id = await self.feishu.send_card(
                    chat_id, {"config": {"wide_screen_mode": True}, "elements": elements}
                )
            elif reply_to:
                source_message_id = await self.feishu.reply_text(reply_to, text)
            else:
                source_message_id = await self.feishu.send_text(chat_id, text)
            source_message_id = receipt_id(source_message_id)
        except DeliveryRejected:
            if used_intentions:
                await self.reflection.record(conversation_id, used_intentions, "rejected")
            raise
        if as_card:
            await self.messages.record_published_card(
                conversation_id, source_message_id, text, image_key
            )
        # Text succeeds independently of the optional meme.
        message_id = await self.messages.append_message(
            conversation_id,
            "assistant",
            text,
            source=source,
            reply_mode=mode,
            source_message_id=source_message_id,
            parent_id=reply_to,
        )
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
        if source == "direct" and proactive_answered:
            self.runtime.stats(conversation_id).record_answer(
                conversation_id, state["last_proactive_ts"]
            )
        if meme_user_text:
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
        await self.feishu.send_image(chat_id, image_key)
        await self.messages.append_message(
            conversation_id, "assistant", "【发送了一张图片】", source="manual"
        )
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
