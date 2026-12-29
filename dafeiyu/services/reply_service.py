from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace

from dafeiyu.config import AppConfig
from dafeiyu.domain.conversation import ConversationContext, spoken_name
from dafeiyu.domain.reply import ConversationDecision, GeneratedReply, reply_json_schema
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.integrations.llm_client import ContentBlockedError, LLMClient
from dafeiyu.repositories.conversation_repo import ConversationRepository
from dafeiyu.repositories.message_repo import MessageRepository
from dafeiyu.repositories.system_repo import SystemRepository
from dafeiyu.runtime import RuntimeState, metrics
from dafeiyu.services.autonomous_service import AutonomousService
from dafeiyu.services.delivery import DeliveryService
from dafeiyu.services.incoming import IncomingMessage, IncomingService
from dafeiyu.services.memory_service import MemoryService
from dafeiyu.services.observer_service import ObserverService
from dafeiyu.services.style_service import StyleService

log = logging.getLogger("dafeiyu")
REACTION_TIMEOUT_SEC = 2


class ReplyService:
    def __init__(
        self,
        config: AppConfig,
        runtime: RuntimeState,
        context: ConversationContext,
        conversations: ConversationRepository,
        messages: MessageRepository,
        system: SystemRepository,
        memory: MemoryService,
        observer: ObserverService,
        incoming: IncomingService,
        delivery: DeliveryService,
        llm: LLMClient,
        style: StyleService,
        autonomous: AutonomousService,
    ):
        self.autonomous = autonomous
        self.config, self.runtime, self.context = config, runtime, context
        self.conversations, self.messages, self.system = conversations, messages, system
        self.memory, self.observer, self.incoming = memory, observer, incoming
        self.delivery, self.llm, self.style = delivery, llm, style

    async def _require_active(self, cid: int) -> None:
        if not await self.conversations.is_active_group(cid):
            raise DeliveryRejected("inactive group")

    async def _recall(
        self,
        conversation_id: int,
        items: list[IncomingMessage],
        history: list[dict],
        query: str,
        people: dict[str, str],
        state: dict,
        quoted_contexts: list[str],
    ) -> tuple[str, ConversationDecision]:
        subjects = {item.sender_open_id for item in items if item.sender_open_id}
        subjects.update(m["open_id"] for item in items for m in item.mentions)
        started = time.monotonic()
        decision = ConversationDecision(subjects)
        if self.memory.identities is not None and self.config.settings.get("memory", {}).get(
            "identity_resolve_enabled", True
        ):
            pending_topic = (
                state["last_proactive_topic"]
                if not state["last_proactive_answered"]
                and any(item.sent_at > state["last_proactive_ts"] for item in items)
                else ""
            )
            speakers = {item.sender_open_id for item in items}
            reflection = self.autonomous.reflection
            hints = await reflection.candidates(conversation_id, speakers, query)
            await self._require_active(conversation_id)
            decision = await self.memory.identities.decide_conversation(
                conversation_id,
                self.llm,
                [
                    {
                        "sender_open_id": item.sender_open_id,
                        "text": item.text[:1000],
                        "mentions": item.mentions,
                        "quoted_context": quoted,
                        "after_proactive": bool(
                            pending_topic and item.sent_at > state["last_proactive_ts"]
                        ),
                    }
                    for item, quoted in zip(items, quoted_contexts, strict=True)
                ],
                history,
                subjects,
                prompt=self.config.dialogue_decision_prompt,
                pending_topic=pending_topic,
                hints=hints,
                timeout=float(
                    self.config.settings.get("memory", {}).get("identity_resolve_timeout_sec", 8)
                ),
            )
            if hints and not self.runtime.input_pending(conversation_id):
                note, intentions = await reflection.resolve(
                    conversation_id, hints, decision.subject_ids & speakers
                )
                decision = replace(
                    decision,
                    reflection=note,
                    intentions=intentions,
                    reflection_version=hints.version if note else None,
                )
        self._timing(conversation_id, "decision", started)
        await self._require_active(conversation_id)
        started = time.monotonic()
        if decision.need_memory:
            recall = await self.memory.build_recall_block(
                conversation_id,
                query=decision.memory_query or query,
                subject_ids=decision.subject_ids,
                people=people,
            )
        elif decision.subject_ids:
            # Skip embedding & vector scan on trivial turns, keeping lightweight subject/identity context.
            recall = await self.memory.build_recall_block(
                conversation_id,
                query="",
                k_recent=0,
                subject_ids=decision.subject_ids,
                people=people,
            )
        else:
            recall = ""
        self._timing(conversation_id, "recall", started)
        return recall, decision

    async def _quoted_context(self, conversation_id: int, parent_id: str) -> str:
        if not parent_id:
            return ""
        parent = await self.messages.find_by_source_message_id(conversation_id, parent_id)
        if not parent or not (parent.get("content") or "").strip():
            return ""
        if parent.get("role") == "assistant":
            who = self.config.character_name
        else:
            who = spoken_name(parent.get("sender_name") or "", parent.get("sender_open_id") or "")
            who = who or "群友"
        snippet = parent["content"].strip().replace("\n", " ")
        if len(snippet) > 200:
            snippet = snippet[:200] + "…"
        return f"【引用 {who} 之前的消息：{snippet}】"

    async def generate(
        self, conversation_id: int, items: list[IncomingMessage], current_ids: set[int]
    ) -> GeneratedReply:
        people: dict[str, str] = {}
        history, state = await self.conversations.load_conversation_context(conversation_id)
        history = [row for row in history if row["id"] not in current_ids]
        query = "\n".join(item.text for item in items)
        quoted_contexts = [
            await self._quoted_context(conversation_id, item.parent_id) for item in items
        ]
        await self._require_active(conversation_id)
        # Style examples are independent of who is being discussed; recall is not.
        style_task = asyncio.create_task(
            self.style.render_examples_block(
                query,
                scope="reply",
                history=history,
                exclude_ids=self.runtime.recent_style_ids(conversation_id),
            )
        )
        recall_task = asyncio.create_task(
            self._recall(conversation_id, items, history, query, people, state, quoted_contexts)
        )
        try:
            (recall, decision), (style_text, example_ids) = await asyncio.gather(
                recall_task, style_task
            )
        except BaseException:
            style_task.cancel()
            recall_task.cancel()
            await asyncio.gather(recall_task, style_task, return_exceptions=True)
            raise
        web_search = self.config.web_search_enabled and decision.need_web_search
        static_system = "\n".join(
            part
            for part in (
                self.config.system_prompt,
                self.config.json_output_prompt,
                self.config.web_search_prompt if web_search else "",
            )
            if part
        )
        messages = self.context.base_messages(
            static_system,
            history,
            people,
        )
        last_ts = float(history[-1].get("ts") or 0.0) if history else 0.0
        time_notice = self.context.current_time_notice(last_message_ts=last_ts)
        tail_parts = [
            part
            for part in (
                recall.strip(),
                decision.notice.strip(),
                time_notice,
                self.context.mood_notice(history),
                style_text,
                self.config.persona_reinforcement,
                decision.guidance(),
            )
            if part
        ]
        if tail_parts:
            messages.append(
                {
                    "role": "system",
                    "content": "\n".join(tail_parts),
                }
            )
        if decision.reflection:
            messages.append({"role": "user", "content": decision.reflection})
        for item, quoted in zip(items, quoted_contexts, strict=True):
            messages.append(
                {
                    "role": "user",
                    "content": self.context.wrap_user(
                        item.text,
                        item.sender_name,
                        people=people,
                        sender_open_id=item.sender_open_id,
                        mentions=item.mentions,
                        quoted_context=quoted,
                    ),
                }
            )
        if example := self.context.long_reply_example(decision):
            messages.append({"role": "system", "content": example})
        await self._require_active(conversation_id)
        started = time.monotonic()
        content = await self.llm.chat_json(
            messages,
            max_tokens=self.config.reply_max_tokens,
            temperature=self.config.reply_temperature,
            web_search=web_search,
            response_schema=reply_json_schema(intentions=decision.intentions),
            search_prose_fallback=GeneratedReply.wrap_plain_text,
            prompt_cache_key=f"dafeiyu:reply:{conversation_id}",
        )
        self._timing(conversation_id, "generation", started)
        reply = replace(
            GeneratedReply.parse(content, decision.intentions),
            example_ids=frozenset(example_ids),
            proactive_answered=decision.proactive_answered,
            reflection_version=decision.reflection_version,
        )
        log.info(
            "reply generated conversation=%d mode=%s chars=%d",
            conversation_id,
            reply.mode,
            len(reply.text),
        )
        return reply

    async def handle_message_event(self, event: dict) -> None:
        envelope = event.get("message") if isinstance(event, dict) else None
        if not isinstance(envelope, dict) or not isinstance(envelope.get("chat_id"), str):
            return
        with self.runtime.parsing(envelope["chat_id"]):
            message = await self.incoming.parse(event)
            if message is None:
                return
            conversation_id = message.conversation_id
            if not await self.conversations.is_active_group(conversation_id, message.chat_id):
                return
        if not message.direct:
            if message.fallback:
                return
            self.runtime.observer_revision[conversation_id] = (
                self.runtime.observer_revision.get(conversation_id, 0) + 1
            )
            self.runtime.observer_buffer.setdefault(conversation_id, []).append(
                {
                    "content": message.text,
                    "sender_name": message.sender_name,
                    "open_id": message.sender_open_id,
                    "ts": message.sent_at,
                    "source_message_id": message.message_id,
                    "parent_id": message.parent_id,
                    "mentions": message.mentions,
                    "content_kind": message.content_kind,
                    "evidence_text": message.evidence_text,
                }
            )
            self.runtime.remember_parent(conversation_id, message.message_id, message.parent_id)
            await self.autonomous.on_observed(conversation_id, message.chat_id, message.parent_id)
            if (
                len(self.runtime.observer_buffer.get(conversation_id, ()))
                >= self.config.observer_flush_max_count
            ):
                await self.observer.flush_observer_buffer(conversation_id)
            return
        self.runtime.remember_parent(conversation_id, message.message_id, message.parent_id)
        self.runtime.advance_dialogue(conversation_id)
        self.runtime.queued_at.setdefault(conversation_id, time.monotonic())
        self.runtime.chat_pending_messages.setdefault(conversation_id, []).append(message)
        async with self.runtime.chat_lock(conversation_id):
            while self.runtime.chat_pending_messages.get(conversation_id):
                pending = self.runtime.chat_pending_messages[conversation_id]
                delay = self._debounce(pending)
                await asyncio.sleep(delay)
                # A follow-up arriving during a short greeting restores the usual batch window.
                if len(pending) > 1 and delay < self.config.reply_debounce_sec:
                    await asyncio.sleep(self.config.reply_debounce_sec - delay)
                active = await self.conversations.is_active_group(conversation_id)
                queued = self.runtime.queued_at.pop(conversation_id)
                self._timing(conversation_id, "queue", queued)
                items = self.runtime.chat_pending_messages.pop(conversation_id, [])
                if not active:
                    continue
                await self._reply_batch(conversation_id, items)
                self._timing(conversation_id, "total", queued)

    @staticmethod
    def _timing(cid: int, stage: str, started: float) -> None:
        metrics.info(
            "reply timing conversation=%d stage=%s ms=%.1f",
            cid,
            stage,
            (time.monotonic() - started) * 1000,
        )

    def _debounce(self, items: list[IncomingMessage]) -> float:
        window = self.config.reply_debounce_sec
        item = items[0]
        text = item.text.strip().rstrip("！!。~～")
        if (
            len(items) == 1
            and not item.fallback
            and text in {"你好", "嗨", "哈喽", "早", "早安", "晚安", "谢谢", "收到", "好的"}
        ):
            return min(window, 0.5)
        return window

    async def _acknowledge(self, message_id: str) -> str:
        emoji = self.config.settings.get("reply", {}).get("processing_reaction", "")
        if not emoji or not message_id:
            return ""
        try:
            async with asyncio.timeout(REACTION_TIMEOUT_SEC):
                return await self.delivery.feishu.add_reaction(message_id, emoji)
        except Exception as exc:
            log.warning("processing reaction unavailable: %s", type(exc).__name__)
            return ""

    async def _clear_acknowledgement(self, cid: int, message_id: str, task: asyncio.Task) -> None:
        reaction_id = await task
        if not reaction_id or not await self.conversations.is_active_group(cid):
            return
        try:
            async with asyncio.timeout(REACTION_TIMEOUT_SEC):
                await self.delivery.feishu.delete_reaction(message_id, reaction_id)
        except Exception as exc:
            log.warning("processing reaction cleanup failed: %s", type(exc).__name__)

    async def _reply_batch(self, conversation_id: int, items: list[IncomingMessage]) -> None:
        # Only messages awaiting generation show a "working" reaction; it never gates the reply.
        acks = [
            (item.message_id, asyncio.create_task(self._acknowledge(item.message_id)))
            for item in items
            if not item.fallback
        ]
        try:
            await self._reply_batch_inner(conversation_id, items)
        finally:
            # Cleanup is tracked for shutdown but must not hold the conversation lock.
            for mid, task in acks:
                self.runtime.spawn(self._clear_acknowledgement(conversation_id, mid, task))

    async def _reply_batch_inner(self, conversation_id: int, items: list[IncomingMessage]) -> None:
        current_ids = set()
        last = items[-1]
        with self.runtime.parsing(last.chat_id):
            await self.observer.flush_observer_buffer(conversation_id)
            for item in items:
                if item.text:
                    current_ids.add(
                        await self.messages.append_message(
                            conversation_id,
                            "user",
                            item.text,
                            sender_name=item.sender_name,
                            sender_open_id=item.sender_open_id,
                            source_message_id=item.message_id,
                            parent_id=item.parent_id,
                            mentions=item.mentions,
                            ts=item.sent_at or None,
                            content_kind=item.content_kind,
                            evidence_text=item.evidence_text,
                        )
                    )
        valid = [item for item in items if not item.fallback]
        generated = False
        if valid:
            try:
                async with asyncio.timeout(self.config.reply_timeout_sec):
                    reply = await self.generate(conversation_id, valid, current_ids)
                    generated = True
            except DeliveryRejected:
                return
            except Exception as exc:
                reason = ""
                if isinstance(exc, json.JSONDecodeError):
                    reason = (
                        f"{exc.msg}; line={exc.lineno} column={exc.colno} "
                        f"position={exc.pos} chars={len(exc.doc)} "
                    )
                log.warning(
                    "reply generation failed conversation=%d error=%s reason=%r",
                    conversation_id,
                    type(exc).__name__,
                    reason,
                )
                fallback_key = (
                    "content_blocked" if isinstance(exc, ContentBlockedError) else "empty_llm"
                )
                reply = GeneratedReply(self.config.fallback_replies[fallback_key], "reaction")
        else:
            fallback_text = self.config.fallback_replies.get(
                last.fallback, self.config.fallback_replies["non_text"]
            )
            reply = GeneratedReply(fallback_text, "reaction")
        try:
            started = time.monotonic()
            await self.delivery.send(
                conversation_id,
                last.chat_id,
                reply.text,
                reply_to=last.message_id,
                mode=reply.mode,
                meme_user_text=(items[0].evidence_text or "")
                if generated and len(items) == 1
                else "",
                proactive_answered=reply.proactive_answered,
                example_ids=reply.example_ids,
                used_intentions=reply.used_intentions,
                reflection_version=reply.reflection_version,
            )
            self._timing(conversation_id, "delivery", started)
        except Exception as exc:
            log.error(
                "reply delivery failed conversation=%d error=%s",
                conversation_id,
                type(exc).__name__,
            )
            return
        if await self.messages.count_unsummarized(conversation_id) > self.config.compress_threshold:
            self.runtime.spawn(self.memory.compress_conversation_memory(conversation_id))
