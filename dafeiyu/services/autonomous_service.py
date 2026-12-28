from __future__ import annotations

import asyncio
import json
import logging
import math
import time

from dafeiyu.config import AppConfig
from dafeiyu.domain.conversation import ConversationContext
from dafeiyu.domain.reply import GeneratedReply, reply_json_schema
from dafeiyu.domain.state import StateDomain
from dafeiyu.integrations.llm_client import LLMClient
from dafeiyu.repositories.conversation_repo import ConversationRepository
from dafeiyu.repositories.message_repo import MessageRepository
from dafeiyu.repositories.system_repo import SystemRepository
from dafeiyu.runtime import RuntimeState
from dafeiyu.services.delivery import DeliveryService
from dafeiyu.services.memory_service import MemoryService
from dafeiyu.services.observer_service import ObserverService
from dafeiyu.services.style_service import StyleService

log = logging.getLogger("dafeiyu")
PROACTIVE_REACTIONS = frozenset({"LAUGH", "THUMBSUP", "HEART", "APPLAUSE", "JIAYI", "SMILE", "OK"})
PROACTIVE_REACTION_TIMEOUT_SEC = 2.0
PARTICIPATION_SCORE_FIELDS = (
    "continuation",
    "bot_relevance",
    "open_topic",
    "other_directed",
)
PARTICIPATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "continuation": {"type": "number"},
        "bot_relevance": {"type": "number"},
        "open_topic": {"type": "number"},
        "other_directed": {"type": "number"},
        "reason": {"type": "string"},
        "topic": {"type": "string"},
        "reaction": {"type": "string"},
        "proactive_answered": {"type": "boolean"},
    },
    "required": [
        "continuation",
        "bot_relevance",
        "open_topic",
        "other_directed",
        "reason",
        "topic",
        "reaction",
        "proactive_answered",
    ],
}


def compute_participation_score(data: dict) -> tuple[float, float]:
    """Validate 4 signal scores in [0, 1] and return (score, continuation)."""
    scores: dict[str, float] = {}
    for key in PARTICIPATION_SCORE_FIELDS:
        raw = data.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"invalid participation score: {key}")
        val = float(raw)
        if not math.isfinite(val) or not 0.0 <= val <= 1.0:
            raise ValueError(f"out-of-range participation score: {key}")
        scores[key] = val
    continuation = scores["continuation"]
    ambient = max(scores["bot_relevance"], scores["open_topic"]) * (1.0 - scores["other_directed"])
    return max(continuation, ambient), continuation


class AutonomousService:
    def __init__(
        self,
        config: AppConfig,
        runtime: RuntimeState,
        state_domain: StateDomain,
        context: ConversationContext,
        conversations: ConversationRepository,
        messages: MessageRepository,
        system: SystemRepository,
        memory: MemoryService,
        observer: ObserverService,
        llm: LLMClient,
        style: StyleService,
        delivery: DeliveryService,
    ):
        self.config, self.runtime, self.state_domain = config, runtime, state_domain
        self.context, self.conversations, self.messages = (
            context,
            conversations,
            messages,
        )
        self.system, self.memory, self.observer = system, memory, observer
        self.llm, self.style, self.delivery = llm, style, delivery
        self.consolidation = None
        self.consolidation_tasks = {}
        self.conversation_tasks = {}
        self.scheduled = None

    def min_gap_remaining(self, state: dict, now: float) -> float:
        last_ts = max(state["last_proactive_ts"], state["last_reply_ts"])
        if last_ts <= 0:
            return 0.0
        return max(0.0, last_ts + self.config.proactive_min_gap_sec - now)

    def speak_threshold(self, state: dict, now: float) -> float:
        last_ts = max(state["last_proactive_ts"], state["last_reply_ts"])
        if last_ts <= 0:
            return self.config.proactive_base_threshold
        elapsed = max(0.0, now - last_ts)
        window = (
            self.config.proactive_cooldown_sec
            if state["last_proactive_answered"]
            else self.config.unanswered_cooldown_sec
        )
        if window <= 0 or elapsed >= window:
            return self.config.proactive_base_threshold
        ratio = 1.0 - (elapsed / window)
        return (
            self.config.proactive_base_threshold
            + (self.config.proactive_high_threshold - self.config.proactive_base_threshold) * ratio
        )

    def eval_interval_sec(self, state: dict, status: dict) -> float:
        base = max(1.0, min(55.0, float(self.config.tick_interval_sec) - 5.0))
        if (
            state["last_proactive_topic"]
            and not state["last_proactive_answered"]
            and status["last_attempt"] >= state["last_proactive_ts"]
        ):
            return max(base, self.config.unanswered_eval_backoff_sec)
        return base

    async def prepare_reply(
        self,
        conversation_id: int,
        prompt: str,
        query: str,
        *,
        max_tokens: int,
        temperature: float | None = None,
        subject_ids: set[str] | None = None,
        include_visual_spec: bool = False,
    ) -> tuple[GeneratedReply, frozenset[str]]:
        history, _ = await self.conversations.load_conversation_context(conversation_id)
        people: dict[str, str] = {}
        recall, (examples, ids) = await asyncio.gather(
            self.memory.build_recall_block(
                conversation_id, query=query, subject_ids=subject_ids, people=people
            ),
            self.style.render_examples_block(
                query,
                scope="proactive",
                history=history,
                exclude_ids=self.runtime.recent_style_ids(conversation_id),
            ),
        )
        static_parts = [self.config.system_prompt]
        if include_visual_spec:
            static_parts.append(self.config.persona_visual_prompt)
        static_parts.append(self.config.autonomous_json_output_prompt)
        messages = self.context.base_messages(
            "\n\n".join(part for part in static_parts if part),
            history,
            people,
        )
        last_ts = float(history[-1].get("ts") or 0.0) if history else 0.0
        time_notice = self.context.current_time_notice(last_message_ts=last_ts)
        tail_parts = [
            part
            for part in (
                recall.strip(),
                time_notice,
                self.context.mood_notice(history),
                examples,
                self.config.persona_reinforcement,
                prompt,
            )
            if part
        ]
        messages.append(
            {
                "role": "system",
                "content": "\n".join(tail_parts),
            }
        )
        messages.append({"role": "user", "content": "[系统触发] 按本次情境自然发言"})
        reply = GeneratedReply.parse(
            await self.llm.chat_json(
                messages,
                max_tokens=max_tokens,
                temperature=(
                    self.config.autonomous_temperature if temperature is None else temperature
                ),
                response_schema=reply_json_schema(include_image_prompt=include_visual_spec),
                prompt_cache_key=f"dafeiyu:auto:{conversation_id}",
            )
        )
        return reply, frozenset(ids)

    async def send_reply(
        self,
        conversation_id: int,
        chat_id: str,
        reply: GeneratedReply,
        *,
        source: str,
        extra_state: dict,
        example_ids: frozenset[str] = frozenset(),
        image_key: str = "",
    ) -> tuple[str, dict]:
        await self.delivery.send(
            conversation_id,
            chat_id,
            reply.text,
            source=source,
            mode=reply.mode,
            example_ids=example_ids,
            image_key=image_key,
            as_card=source in {"dream", "diary"} and self.config.card_enabled,
        )
        now = time.time()
        state = await self.conversations.mutate_state(
            conversation_id,
            lambda s: {
                **s,
                "last_update_ts": now,
                "last_proactive_ts": now,
                **extra_state,
            },
        )
        if await self.messages.count_unsummarized(conversation_id) > self.config.compress_threshold:
            self.runtime.spawn(self.memory.compress_conversation_memory(conversation_id))
        return reply.text, state

    async def fresh_activity(self, conversation_id: int, state: dict, until_id: int, now: float):
        rows = await self.messages.recent_messages(conversation_id, limit=15)
        last_activity = max(state["last_reply_ts"], state["last_proactive_ts"])
        fresh = [
            r
            for r in rows
            if r["role"] == "user"
            and r["id"] > until_id
            and r["ts"] > last_activity
            and 0
            <= now - r["ts"]
            <= float(self.config.settings.get("autonomous", {}).get("fresh_activity_sec", 180))
        ]
        return rows, fresh if len(fresh) >= self.config.proactive_min_new_msgs else []

    @staticmethod
    def _recent_query_and_subjects(rows: list[dict]) -> tuple[str, set[str]]:
        human_rows = [r for r in rows[-8:] if r.get("role") == "user"]
        query = "\n".join(
            (r.get("content") or "").strip() for r in human_rows if (r.get("content") or "").strip()
        )[-1000:]
        subjects = {r["sender_open_id"] for r in human_rows if r.get("sender_open_id")}
        subjects.update(
            m["open_id"]
            for r in human_rows
            for m in (r.get("mentions") or ())
            if isinstance(m, dict) and m.get("open_id")
        )
        return query, subjects

    async def _react_quietly(self, message_id: str, emoji: str) -> None:
        if not message_id or emoji not in PROACTIVE_REACTIONS:
            return
        try:
            async with asyncio.timeout(PROACTIVE_REACTION_TIMEOUT_SEC):
                await self.delivery.feishu.add_reaction(message_id, emoji)
        except Exception as exc:
            log.warning("proactive reaction unavailable: %s", type(exc).__name__)

    async def _decide_participation(
        self,
        rows: list[dict],
        state: dict,
        *,
        conversation_id: int | None = None,
        now: float | None = None,
        fresh_ids: set[int] | None = None,
    ) -> tuple[tuple[str, str] | None, str, bool]:
        now = time.time() if now is None else now
        people: dict[str, str] = {}
        lines = [
            ("[新消息] " if fresh_ids and r.get("id") in fresh_ids else "[较早消息] ")
            + (
                self.context.wrap_user(
                    r["content"],
                    r["sender_name"],
                    is_observer=r.get("is_observer", False),
                    people=people,
                    sender_open_id=r.get("sender_open_id", ""),
                    mentions=r.get("mentions", ()),
                )
                if r["role"] == "user"
                else self.config.character_name + ": " + r["content"]
            )
            for r in rows[-8:]
        ]
        clock = self.state_domain.format_local_clock(now)
        user_payload = (
            f"当前时间：{clock}\n"
            + "最近群聊：\n"
            + "\n".join(lines)
            + "\n上次主动话题："
            + state["last_proactive_topic"]
            + "\n上次主动话题是否已被人回应："
            + str(state["last_proactive_answered"])
            + "\n若上次未获回应，避免语义重复；不要只比话题字面。请客观给各维度打分。"
        )
        data = json.loads(
            await self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": self.config.proactive_eval_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_payload,
                    },
                ],
                max_tokens=350,
                decision=True,
                temperature=0.0,
                response_schema=PARTICIPATION_JSON_SCHEMA,
                prompt_cache_key="dafeiyu:participation",
            )
        )
        if not isinstance(data, dict):
            raise ValueError("invalid participation decision")
        score, continuation = compute_participation_score(data)
        answered = data.get("proactive_answered", False)
        if type(answered) is not bool:
            raise ValueError("invalid participation flags")
        if not isinstance(data.get("reason", ""), str) or not isinstance(
            data.get("topic", ""), str
        ):
            raise ValueError("invalid participation reason/topic")
        threshold = self.speak_threshold(state, now)
        log.info(
            "proactive eval conversation=%s score=%.2f threshold=%.2f continuation=%.2f answered=%s",
            conversation_id,
            score,
            threshold,
            continuation,
            answered,
        )
        if score < threshold:
            reaction = str(data.get("reaction") or "").strip()
            return None, reaction if reaction in PROACTIVE_REACTIONS else "", answered
        reason, topic = (
            str(data.get("reason") or "").strip(),
            str(data.get("topic") or "").strip(),
        )
        if not reason or not topic:
            raise ValueError("empty participation reason/topic")
        if continuation >= score and continuation >= 0.5:
            reason = "群友正在延续与你的对话，请直接接续回答：" + reason
        return (reason, topic), "", answered

    async def participation_decision(
        self,
        rows: list[dict],
        state: dict,
        *,
        conversation_id: int | None = None,
        now: float | None = None,
    ) -> tuple[str, str] | None:
        decision, _reaction, _answered = await self._decide_participation(
            rows, state, conversation_id=conversation_id, now=now
        )
        return decision

    async def evaluate_proactive_speaking(
        self, conversation_id: int, state: dict, *, allow_reaction: bool = True
    ) -> tuple[str, str] | None:
        revision = self.runtime.dialogue_revision.get(conversation_id, 0)
        status = await self.conversations.evaluation_status(conversation_id)
        now = time.time()
        if now - status["last_attempt"] < self.eval_interval_sec(state, status):
            return None
        rows, fresh = await self.fresh_activity(conversation_id, state, status["until_id"], now)
        if not fresh or self.runtime.stale(conversation_id, revision):
            return None
        await self.conversations.record_evaluation(conversation_id, None, now)
        stats = self.runtime.stats(conversation_id)
        stats.evaluated += 1
        stats.report(conversation_id)
        try:
            async with asyncio.timeout(self.config.reply_timeout_sec):
                decision, reaction, answered = await self._decide_participation(
                    rows,
                    state,
                    conversation_id=conversation_id,
                    now=now,
                    fresh_ids={r["id"] for r in fresh},
                )
            if self.runtime.stale(conversation_id, revision):
                return None
            if answered and state["last_proactive_topic"] and not state["last_proactive_answered"]:
                await self.conversations.mutate_state(
                    conversation_id,
                    lambda s: (
                        {**s, "last_proactive_answered": True}
                        if s["last_proactive_ts"] == state["last_proactive_ts"]
                        else s
                    ),
                )
                state["last_proactive_answered"] = True
                stats.record_answer(conversation_id, state["last_proactive_ts"])
            await self.conversations.record_evaluation(
                conversation_id, max(r["id"] for r in fresh), now
            )
            if (
                decision is None
                and reaction
                and allow_reaction
                and fresh[-1].get("is_observer")
                and not self.runtime.stale(conversation_id, revision)
            ):
                target_mid = str(fresh[-1].get("source_message_id") or "").strip()
                if target_mid:
                    self.runtime.spawn(self._react_quietly(target_mid, reaction))
            return decision
        except Exception as exc:
            log.warning(
                "interjection evaluation failed conversation=%d error=%s",
                conversation_id,
                type(exc).__name__,
            )
            return None

    async def _prepare_interjection(
        self, cid: int, trigger: str
    ) -> tuple[GeneratedReply, frozenset[str]]:
        rows = await self.messages.recent_messages(cid, limit=10)
        query, subjects = self._recent_query_and_subjects(rows)
        async with asyncio.timeout(self.config.reply_timeout_sec):
            return await self.prepare_reply(
                cid,
                self.config.proactive_prompt.format(trigger=trigger),
                query or trigger,
                max_tokens=self.config.reply_max_tokens,
                subject_ids=subjects,
            )

    async def _send_interjection(self, cid, chat_id, topic, reply, ids):
        return await self.send_reply(
            cid,
            chat_id,
            reply,
            source="proactive",
            example_ids=ids,
            extra_state={"last_proactive_topic": topic, "last_proactive_answered": False},
        )

    async def proactive_speak(
        self, conversation_id: int, chat_id: str, trigger: str, topic: str = ""
    ) -> tuple[str, dict]:
        async with self.runtime.chat_lock(conversation_id):
            await self.observer.flush_observer_buffer(conversation_id)
            reply, ids = await self._prepare_interjection(conversation_id, trigger)
            return await self._send_interjection(conversation_id, chat_id, topic, reply, ids)

    async def maybe_interject(self, conversation_id: int, chat_id: str) -> bool:
        cid = conversation_id
        lock = self.runtime.chat_lock(cid)
        revision = self.runtime.dialogue_revision.get(cid, 0)
        if lock.locked() or self.runtime.stale(cid, revision):
            return False
        handled, sent = await self.scheduled.maybe_publish(cid, chat_id)
        if handled:
            return sent
        state = await self.conversations.load_conversation_state(cid)
        now = time.time()
        if (
            lock.locked()
            or self.runtime.stale(cid, revision)
            or self.state_domain.is_weekend_rest(now)
            or self.min_gap_remaining(state, now) > 0
        ):
            return False
        evaluation = await self.evaluate_proactive_speaking(cid, state)
        if not evaluation or lock.locked() or self.runtime.stale(cid, revision):
            return False
        trigger, topic = evaluation
        reply, ids = await self._prepare_interjection(cid, trigger)
        async with lock:
            current = await self.conversations.load_conversation_state(cid)
            now = time.time()
            if (
                self.runtime.stale(cid, revision)
                or self.state_domain.is_weekend_rest(now)
                or self.min_gap_remaining(current, now) > 0
            ):
                return False
            _, sent_state = await self._send_interjection(cid, chat_id, topic, reply, ids)
            stats = self.runtime.stats(cid)
            stats.sent += 1
            stats.pending_ts = sent_state["last_proactive_ts"]
            stats.report(cid)
            return True

    async def tick_conversation(
        self,
        conversation_id: int,
        chat_id: str,
        now: float | None = None,
        *,
        run_internal: bool = True,
    ) -> bool:
        now = time.time() if now is None else now
        if run_internal and self.consolidation is not None:
            await self.observer.flush_observer_buffer(conversation_id)
            await self.consolidation.maybe_consolidate(conversation_id, now)
        await self.observer.flush_observer_buffer(conversation_id)
        return await self.maybe_interject(conversation_id, chat_id)

    async def _consolidate_and_publish(self, conversation_id: int, chat_id: str) -> None:
        if await self.consolidation.maybe_consolidate(conversation_id):
            await self.scheduled.maybe_publish(conversation_id, chat_id)

    async def tick_all_conversations(self) -> None:
        await self.system.clean_old_events()
        await self.observer.flush_all()
        for row in await self.conversations.tick_targets():
            try:
                cid = row["id"]
                task = self.consolidation_tasks.get(cid)
                if self.consolidation is not None and (task is None or task.done()):
                    self.consolidation_tasks[cid] = self.runtime.spawn(
                        self._consolidate_and_publish(cid, row["chat_id"])
                    )
                task = self.conversation_tasks.get(cid)
                if task is None or task.done():
                    self.conversation_tasks[cid] = self.runtime.spawn(
                        self.tick_conversation(cid, row["chat_id"], run_internal=False)
                    )
            except Exception as exc:
                log.error(
                    "autonomous task failed conversation=%d error=%s",
                    row["id"],
                    type(exc).__name__,
                )

    def _next_tick_delay(self, now: float | None = None) -> float:
        now = time.time() if now is None else now
        sec_of_day = (now + self.config.proactive_tz_offset_hours * 3600) % 86400
        hours = {event["hour"] for event in self.config.scheduled_events}
        if self.config.consolidation["enabled"]:
            hours.add(self.config.consolidation["hour"])
        deltas = [float(self.config.tick_interval_sec)]
        for hour in hours:
            delta = hour * 3600 + 1.0 - sec_of_day
            if delta <= 0:
                delta += 86400.0
            deltas.append(delta)
        return max(1.0, min(deltas))

    async def run_loop(self) -> None:
        while True:
            await asyncio.sleep(self._next_tick_delay())
            try:
                await self.tick_all_conversations()
            except Exception as exc:
                log.error("autonomous loop failed: %s", type(exc).__name__)
