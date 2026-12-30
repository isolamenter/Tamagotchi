from __future__ import annotations

import asyncio
import json
import logging
import time

from dafeiyu.domain.consolidation import (
    CONSOLIDATION_JSON_SCHEMA,
    PROMPT,
    json_text_prefix,
    validate_result,
)
from dafeiyu.domain.conversation import spoken_name
from dafeiyu.repositories.identity_repo import same_scope

log = logging.getLogger("dafeiyu")


class ConsolidationService:
    def __init__(self, config, runtime, state_domain, identities, memory, llm):
        self.config, self.runtime, self.state_domain = config, runtime, state_domain
        self.identities, self.memory, self.llm = identities, memory, llm
        self.locks: dict[int, asyncio.Lock] = {}
        self.model_limit = asyncio.Semaphore(1)

    async def maybe_consolidate(
        self, cid: int, now: float | None = None, *, independent=False, resume=False
    ) -> bool:
        if self.config.daily_life_enabled and not independent:
            return False
        now = time.time() if now is None else now
        options = self.config.consolidation
        date, hour = self.state_domain.local_date_hour(now)
        if not options["enabled"] or (not resume and hour < options["hour"]):
            return False
        lock = self.locks.setdefault(cid, asyncio.Lock())
        if lock.locked():
            return False
        async with lock, self.model_limit:  # Not chat_lock: human replies remain available.
            if self.runtime.input_pending(cid) or not await self.memory.memory_repo.group_active(
                cid
            ):
                # Received human messages must be stored before freezing the snapshot.
                return False
            state = await self.identities.begin_attempt(
                cid,
                date,
                now,
                options["max_calls_per_day"],
                options["retry_sec"],
                initial_lookback_days=options.get("initial_lookback_days", 0),
                resume_since=(now - (now + self.config.proactive_tz_offset_hours * 3600) % 86400)
                if resume
                else None,
            )
            if state is None:
                return False
            date = state["run_date"]
            try:
                diary_event = next(
                    (e for e in self.config.scheduled_events if e["kind"] == "diary"), None
                )
                base_prompt = (
                    PROMPT
                    + "\n【仅用于 diary.text 的角色口吻，不改变记忆事实判断和输出结构】\n"
                    + self.config.persona["style"]["prompt"]
                )
                diary_suffix = (
                    ("\n【日记写作要求】\n" + diary_event["instruction"]) if diary_event else ""
                )
                max_prompt_len = len(base_prompt) + len(diary_suffix)
                local_sec = (now + self.config.proactive_tz_offset_hours * 3600) % 86400
                today_midnight = now - local_sec
                # Messages received after yesterday's consolidation hour belong to today's cycle.
                cycle_start = today_midnight - (24 - options["hour"]) * 3600
                rows = await self.identities.pending(cid, state, options["max_messages"])
                if not rows:
                    await self.identities.commit(
                        cid, state, state["target_id"], 0, [], [], now, diary=None
                    )
                    return False
                rows = same_scope(rows)
                # Only private-only analysis may see the restricted members' context.
                omit = set(state["private_authors"]) if rows[0]["allow_public"] else set()
                # Keep pre-cycle backlog separate so diary_enabled never spans old and current cycles.
                if rows[0]["ts"] <= cycle_start:
                    prefix = []
                    for r in rows:
                        if r["ts"] > cycle_start:
                            break
                        prefix.append(r)
                    rows = prefix
                subjects = {r["sender_open_id"] for r in rows if r["sender_open_id"]}
                subjects.update(m["open_id"] for r in rows for m in json.loads(r["mentions_json"]))
                subjects -= omit
                known = await self.identities.aliases(cid, subjects)
                if omit:
                    known = [
                        alias
                        for alias in known
                        if not any(
                            e.get("reporter_id") in omit for e in json.loads(alias["evidence"])
                        )
                    ]
                known = [{k: r[k] for k in ("subject_open_id", "alias", "status")} for r in known]
                # Bound context independently of backlog or individual message size.
                known_json = json.dumps(known, ensure_ascii=False)
                side_budget = max(512, (options["max_context_chars"] - max_prompt_len - 2000) // 5)
                while len(known_json) > side_budget:
                    known.pop()
                    known_json = json.dumps(known, ensure_ascii=False)
                profiles = await self.memory.memory_repo.subject_cards(
                    cid, subjects, 64, profiles_only=True
                )
                profiles = [
                    {
                        k: p[k]
                        for k in (
                            "id",
                            "subject_ids",
                            "profile_key",
                            "what",
                            "confidence",
                            "when",
                            "created_at",
                            "expires_at",
                        )
                    }
                    for p in profiles
                    if p["profile_key"] and not omit.intersection(p["reporter_ids"])
                ]
                while len(json.dumps(profiles, ensure_ascii=False)) > side_budget:
                    profiles.pop()
                remaining = (
                    options["max_context_chars"]
                    - len(json.dumps(profiles, ensure_ascii=False))
                    - max_prompt_len
                    - len(known_json)
                    - 2000
                )
                events, until, offset = [], state["until_id"], state["next_offset"]
                for row in rows:
                    start = offset if not events else 0
                    record = {
                        k: row[k]
                        for k in (
                            "id",
                            "sender_open_id",
                            "sender_name",
                            "source_message_id",
                            "ts",
                            "source",
                            "content_kind",
                        )
                    }
                    record.update(
                        sender_name=spoken_name(row["sender_name"], row["sender_open_id"]),
                        mentions=json.loads(row["mentions_json"]),
                        start_offset=start,
                        legacy_unverified=row["evidence_text"] is None
                        or row["source"] == "imported",
                        diary_eligible=bool(
                            diary_event
                            and row["evidence_text"] is not None
                            and row["source"] != "imported"
                            and row["allow_public"]
                            and row["ts"] > cycle_start
                        ),
                        content="",
                        content_complete=False,
                    )
                    overhead = len(json.dumps(record, ensure_ascii=False)) + 4
                    # JSON escaping can multiply content size; calculate the actual serialized size.
                    available = remaining - overhead
                    if available < 128:
                        break
                    text = (
                        row["content"] if row["evidence_text"] is None else row["evidence_text"]
                    )[start:]
                    take = len(json_text_prefix(text, available))
                    if take == 0 and text:
                        break
                    record.update(content=text[:take], content_complete=take == len(text))
                    events.append(record)
                    remaining -= len(json.dumps(record, ensure_ascii=False)) + 4
                    if take < len(text):
                        offset = start + take
                        break
                    until, offset = row["id"], 0
                if not events:
                    raise ValueError("context budget cannot fit event metadata")
                has_diary_eligible = bool(diary_event and any(e["diary_eligible"] for e in events))
                prompt = base_prompt + (diary_suffix if has_diary_eligible else "")
                payload = {
                    "known_aliases": known,
                    "known_profiles": profiles,
                    # Platform IDs are retained for persisted provenance, not model references.
                    "events": [
                        {k: v for k, v in event.items() if k != "source_message_id"}
                        for event in events
                    ],
                    "diary_date": date,
                    "diary_enabled": has_diary_eligible,
                }
                if has_diary_eligible:
                    existing_draft = await self.identities.diary_draft(cid)
                    if (
                        not omit
                        and existing_draft
                        and existing_draft.get("date") == date
                        and existing_draft.get("text")
                    ):
                        # Optional diary context must never block the human evidence batch.
                        candidate = {**payload, "existing_diary_draft": existing_draft["text"]}
                        if (
                            len(prompt) + len(json.dumps(candidate, ensure_ascii=False))
                            <= options["max_context_chars"]
                        ):
                            payload = candidate
                    # A reply may restate a restricted source without mentioning its author.
                    assistant_rows = (
                        []
                        if omit
                        else await self.identities.recent_assistant_replies(
                            cid, since_ts=cycle_start, limit=20
                        )
                    )
                    if assistant_rows:
                        budget_left = (
                            options["max_context_chars"]
                            - len(prompt)
                            - len(json.dumps(payload, ensure_ascii=False))
                            - 256
                        )
                        assistant_ctx = [
                            {"ts": r["ts"], "content": (r["content"] or "")[:300]}
                            for r in assistant_rows
                        ]
                        while (
                            assistant_ctx
                            and len(json.dumps(assistant_ctx, ensure_ascii=False)) > budget_left
                        ):
                            assistant_ctx.pop(0)
                        if assistant_ctx:
                            payload["assistant_context"] = assistant_ctx
                request = json.dumps(payload, ensure_ascii=False)
                if len(prompt) + len(request) > options["max_context_chars"]:
                    raise ValueError("context budget exceeded")
                if not await self.identities.can_review(cid, state["visibility"]):
                    return False
                content = await asyncio.wait_for(
                    self.llm.chat_json(
                        [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": request},
                        ],
                        max_tokens=options["max_output_tokens"],
                        temperature=0.35 if has_diary_eligible else 0.2,
                        response_schema=CONSOLIDATION_JSON_SCHEMA,
                        prompt_cache_key=f"dafeiyu:consolidate:{cid}",
                    ),
                    timeout=options["timeout_sec"],
                )
                aliases, cards, diary = validate_result(content, events, profiles)
                inserted = await self.identities.commit(
                    cid, state, until, offset, aliases, cards, now, diary=diary
                )
                await self.memory.memory_repo.prune_inactive_embeddings(cid)
            except Exception as exc:
                log.warning(
                    "daily consolidation failed conversation=%d error=%s",
                    cid,
                    type(exc).__name__,
                )
                await self.identities.fail(cid, type(exc).__name__)
                return False
            self.memory.schedule_embeddings(inserted)
            return True
