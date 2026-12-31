from __future__ import annotations

import asyncio
import logging
from collections import Counter, deque
from collections.abc import Coroutine
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

STYLE_HISTORY_WINDOW = 6


metrics = logging.getLogger("dafeiyu.metrics")


@dataclass
class InterjectionStats:
    evaluated: int = 0
    sent: int = 0
    answered: int = 0
    fast_evaluated: int = 0
    fast_sent: int = 0
    pending_ts: float | None = None

    def record_answer(self, cid: int, ts: float) -> None:
        if self.pending_ts == ts:
            self.answered += 1
            self.pending_ts = None
            self.report(cid)

    def report(self, cid: int) -> None:
        metrics.info(
            "interjections conversation=%d evaluated=%d sent=%d answered=%d send_rate=%.4f answer_rate=%.4f fast_evaluated=%d fast_sent=%d tick_evaluated=%d",
            cid,
            self.evaluated,
            self.sent,
            self.answered,
            self.sent / max(self.evaluated, 1),
            self.answered / max(self.sent, 1),
            self.fast_evaluated,
            self.fast_sent,
            self.evaluated - self.fast_evaluated,
        )


@dataclass
class RuntimeState:
    token_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    compress_locks: dict[int, asyncio.Lock] = field(default_factory=dict)
    state_locks: dict[int, asyncio.Lock] = field(default_factory=dict)
    chat_locks: dict[int, asyncio.Lock] = field(default_factory=dict)
    observer_locks: dict[int, asyncio.Lock] = field(default_factory=dict)
    observer_buffer: dict[int, list[dict]] = field(default_factory=dict)
    chat_pending_messages: dict[int, list[dict]] = field(default_factory=dict)
    chat_ids: dict[int, str] = field(default_factory=dict)
    parsing_inputs: Counter[str] = field(default_factory=Counter)
    background_tasks: set[asyncio.Task] = field(default_factory=set)
    last_style_ids: dict[int, set[str]] = field(default_factory=dict)
    style_history: dict[int, deque[set[str]]] = field(default_factory=dict)

    # Invalidate speculative work even if a direct reply finishes before the model returns.
    dialogue_revision: dict[int, int] = field(default_factory=dict)
    observer_revision: dict[int, int] = field(default_factory=dict)
    interjections: dict[int, InterjectionStats] = field(default_factory=dict)
    queued_at: dict[int, float] = field(default_factory=dict)

    audio_turns: dict[tuple[int, str], str] = field(default_factory=dict)

    parents: dict[int, dict[str, str]] = field(default_factory=dict)
    last_bot_ts: dict[int, float] = field(default_factory=dict)
    last_interjection_mid: dict[int, str] = field(default_factory=dict)

    def can_answer(self, cid: int, parent: str, sent_at: float, topic_ts: float) -> bool:
        """Without a known receipt, leave the reference judgment to the decision model."""
        target = self.last_interjection_mid.get(cid)
        return sent_at > topic_ts and (not parent or not target or parent == target)

    @contextmanager
    def parsing(self, chat_id: str):
        """Include member lookup, captioning and writes that are outside the queue."""
        self.parsing_inputs[chat_id] += 1
        try:
            yield
        finally:
            self.parsing_inputs[chat_id] -= 1
            if not self.parsing_inputs[chat_id]:
                del self.parsing_inputs[chat_id]

    def input_pending(self, cid: int, chat_id: str | None = None) -> bool:
        # A publisher may already own chat_lock. Only count unpersisted inputs here.
        flushing = self.observer_locks.get(cid)
        return bool(
            self.parsing_inputs.get(chat_id or self.chat_ids.get(cid, ""))
            or self.chat_pending_messages.get(cid)
            or self.observer_buffer.get(cid)
            or (flushing and flushing.locked())
        )

    def remember_audio(self, cid: int, mid: str, text: str, ttl: float) -> None:
        key = (cid, mid)
        self.audio_turns[key] = text
        asyncio.get_running_loop().call_later(ttl, self.audio_turns.pop, key, None)

    def remember_parent(self, cid: int, mid: str, parent: str) -> None:
        if parent:
            links = self.parents.setdefault(cid, {})
            links[mid] = parent
            if len(links) > 128:
                links.pop(next(iter(links)))

    def stats(self, cid: int) -> InterjectionStats:
        return self.interjections.setdefault(cid, InterjectionStats())

    def advance_dialogue(self, cid: int) -> None:
        self.dialogue_revision[cid] = self.dialogue_revision.get(cid, 0) + 1

    def stale(self, cid: int, revision: int) -> bool:
        return (
            bool(self.chat_pending_messages.get(cid))
            or self.dialogue_revision.get(cid, 0) != revision
        )

    def recent_style_ids(self, conversation_id: int) -> set[str]:
        history = self.style_history.get(conversation_id)
        if history:
            merged: set[str] = set()
            for item in history:
                merged.update(item)
            return merged
        return set(self.last_style_ids.get(conversation_id, set()))

    def record_style_ids(
        self, conversation_id: int, example_ids: set[str] | frozenset[str]
    ) -> None:
        current = set(example_ids)
        self.last_style_ids[conversation_id] = current
        window = self.style_history.setdefault(conversation_id, deque(maxlen=STYLE_HISTORY_WINDOW))
        window.append(current)

    def spawn(self, coroutine: Coroutine[Any, Any, Any]) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self.background_tasks.add(task)

        def done(completed: asyncio.Task) -> None:
            self.background_tasks.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                logging.getLogger("dafeiyu").error(
                    "background task failed: %s", type(completed.exception()).__name__
                )

        task.add_done_callback(done)
        return task

    async def close(self) -> None:
        tasks = list(self.background_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def compress_lock(self, conversation_id: int) -> asyncio.Lock:
        lock = self.compress_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self.compress_locks[conversation_id] = lock
        return lock

    def state_lock(self, conversation_id: int) -> asyncio.Lock:
        """串行化同一会话对 会话运行状态 的所有「读-改-写」。"""
        lock = self.state_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self.state_locks[conversation_id] = lock
        return lock

    def chat_lock(self, conversation_id: int) -> asyncio.Lock:
        """串行化同一会话的直接回复处理，防止并发竞争。"""
        lock = self.chat_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self.chat_locks[conversation_id] = lock
        return lock
