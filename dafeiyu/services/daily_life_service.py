"""Coordinate the linked daily cycle and the two existing independent jobs."""

import asyncio
import json
import time

from dafeiyu.domain import daily_life
from dafeiyu.domain.conversation import prompt_person, spoken_name
from dafeiyu.domain.creations import creation_view
from dafeiyu.domain.reflection import encode
from dafeiyu.repositories.daily_life_repo import DailyLifeRepository
from dafeiyu.repositories.identity_repo import same_scope
from dafeiyu.runtime import metrics
from dafeiyu.services.daily_diagnostics import DailyAttempt


class DailyLifeService:
    def __init__(self, config, consolidation, reflection, publication):
        self.config = config
        self.daily, self.reflection, self.publication = consolidation, reflection, publication
        self.state, self.runtime = consolidation.state_domain, consolidation.runtime
        self.observer = reflection.observer
        self.conversations = self.observer.conversation_repo
        self.repo = DailyLifeRepository(self.conversations.db)

    async def run(self, cid, now=None, *, automatic=True):
        """Called identically by automatic and GM ticks. Never deliver from this method."""
        if not await self.conversations.is_active_group(cid):
            return False
        ts = time.time() if now is None else now
        day, hour = self.state.local_date_hour(ts)
        enabled = self.config.daily_life_enabled
        mode = await asyncio.to_thread(self.repo.mode, cid, day, enabled)
        if mode != "linked":
            if mode == "resume":
                return await self._resume_separate(cid, ts)
            if automatic:
                # An explicit single-group GM tick did not request independent reflection.
                self.reflection.schedule(cid, self.runtime, now)
            await self.observer.flush_observer_buffer(cid)
            return await self.daily.maybe_consolidate(cid, now, independent=True)
        if not (self.reflection.enabled and self.config.consolidation["enabled"]):
            metrics.info(
                "daily life paused conversation=%d reason=frozen_dependencies_disabled", cid
            )
            return False

        lock = self.daily.locks.setdefault(cid, asyncio.Lock())
        if lock.locked():
            return False
        async with lock:
            attempt = DailyAttempt()
            try:
                async with self.daily.model_limit, self.reflection.limit:
                    await self.observer.flush_observer_buffer(cid)
                    if self.runtime.input_pending(cid) or self.runtime.chat_lock(cid).locked():
                        return False
                    if now is None:
                        ts = time.time()
                        day, hour = self.state.local_date_hour(ts)
                    job = await asyncio.to_thread(
                        self.repo.begin,
                        cid,
                        day,
                        ts,
                        enabled and hour >= self.config.reflection["hour"],
                        self.config,
                    )
                    if job:
                        attempt = DailyAttempt("prepare", job["step"], job["calls"])
                        if not await self._step(job, now, attempt):
                            return False
                attempt.stage = "diary"
                if (
                    self.config.daily_life_enabled
                    and hour >= self.config.reflection["hour"]
                    and any(e["kind"] == "diary" for e in self.config.scheduled_events)
                ):
                    await self.observer.flush_observer_buffer(cid)
                    return await self.publication.write_diary(cid, now)
            except Exception as exc:
                attempt.report(cid, exc)
            return False

    async def _resume_separate(self, cid, ts):
        await self.observer.flush_observer_buffer(cid)
        facts, reflection = await asyncio.to_thread(self.repo.unfinished, cid)
        if reflection:
            await self.reflection.run(cid, ts, independent=True)
        if facts:
            return await self.daily.maybe_consolidate(cid, ts, independent=True, resume=True)
        return False

    async def _step(self, job, now, attempt: DailyAttempt):
        cid = job["cid"]
        started = time.monotonic()
        opts = self.config.reflection
        rows, more = await asyncio.to_thread(
            self.repo.batch,
            job,
            self.config.consolidation["max_messages"],
            opts["max_context_chars"],
        )
        if not rows:
            raise ValueError("missing life snapshot")
        segment = same_scope(rows)
        more = more or len(segment) < len(rows)
        rows = segment
        actors = {r["sender_open_id"] for r in rows if r["sender_open_id"]}
        actors.update(m["open_id"] for r in rows for m in r["mentions"] if m.get("open_id"))
        if rows[0]["allow_public"]:
            actors.difference_update(job.get("private_authors", ()))
        aliases = await self.daily.identities.aliases(cid, actors)
        profiles = await self.daily.memory.memory_repo.subject_cards(
            cid, actors, 80, profiles_only=True, now=job["frozen"]
        )
        history = await asyncio.to_thread(self.reflection.repo.history, cid, job)
        marks = await asyncio.to_thread(self.repo.outcomes, cid)
        prompt, payload, events, history, profiles, people, done = self._prepare(
            job,
            rows,
            more,
            actors,
            aliases,
            profiles,
            history,
            marks,
        )
        if not self.reflection.enabled or not await self.daily.identities.can_review(
            cid, job.get("visibility", 0)
        ):
            return False
        attempt.stage = "sol"
        raw = await asyncio.wait_for(
            self.daily.llm.chat_json(
                [{"role": "system", "content": prompt}, {"role": "user", "content": payload}],
                max_tokens=opts["max_output_tokens"],
                temperature=0.2,
                reflection=True,
                response_schema=daily_life.SCHEMA,
                prompt_cache_key=f"dafeiyu:daily-life:{cid}",
            ),
            timeout=opts["timeout_sec"],
        )
        attempt.stage = "validate"
        daily_life.accept(
            raw, job, events, history, profiles, people, self.config.proactive_tz_offset_hours
        )
        finished = time.time() if now is None else now
        job["public"] = job.get("public", True) and self.config.daily_life_enabled
        attempt.stage = "checkpoint"
        inserted = await asyncio.to_thread(
            self.repo.checkpoint, job, done, finished, self.state.local_date_hour(finished)[0]
        )
        metrics.info(
            "daily life conversation=%d cycle=%s attempts=%d step=%d done=%s target=%d ms=%d",
            cid,
            job["cycle"],
            job["calls"],
            job["step"],
            done,
            job["until"],
            (time.monotonic() - started) * 1000,
        )
        if done:
            attempt.stage = "embeddings"
            self.daily.memory.schedule_embeddings(inserted)
            await self.daily.memory.memory_repo.prune_inactive_embeddings(cid)
        return done

    def _prepare(self, job, rows, more, actors, aliases, profiles, history, marks):
        prompt = (
            daily_life.PROMPT + "\n固定人格，仅供理解角色：\n" + self.config.persona_style_prompt
        )
        budget = self.config.reflection["max_context_chars"] - len(prompt)
        clock = self.state.format_local_clock
        now = job["frozen"]
        start = now - (now + self.config.proactive_tz_offset_hours * 3600) % 86400
        start -= (24 - self.config.consolidation["hour"]) * 3600
        people = {}

        def person(uid):
            return prompt_person(people, uid) if uid else ""

        for row in rows:
            person(row["sender_open_id"])
        payload = dict(
            now=clock(now),
            cycle=job["cycle"],
            events=[],
            history=[],
            known_aliases=[],
            known_profiles=[],
            draft=[],
            creations=[],
            materials={
                kind: [
                    {k: v for k, v in c.items() if k not in ("refs", "human_refs")}
                    for c in candidates
                ]
                for kind, candidates in job["materials"].items()
                if kind in {"diary_candidates", "dream_candidates"}
            },
            final=False,
        )
        # Reserve at least half of the available space for incremental originals.
        side = budget // 2 - len(encode(payload))

        def add(key, value):
            nonlocal side
            size = len(encode(value)) + 1
            if size > side:
                return False
            payload[key].append(value)
            side -= size
            return True

        if job.get("interactions"):
            payload["interactions"] = []
            remaining = []
            for entry in job["interactions"]:
                item = {k: v for k, v in entry.items() if not k.startswith("_")}
                if not add("interactions", item):
                    remaining.append(entry)
                elif "_key" in entry:
                    job.setdefault("interaction_receipts", []).append(
                        (entry["_key"], entry["_version"], entry.get("_expires"))
                    )
            job["interactions"] = remaining
        omit = set(job.get("private_authors", ())) if rows[0]["allow_public"] else set()
        for item in creation_view(job["creations"], "\n".join(r["text"] for r in rows), now):
            add("creations", item)
        for item in job["draft"]:
            if omit and (
                item["subject"] in omit or any(e["sender"] in omit for e in item["evidence"])
            ):
                continue
            if item["subject"] and item["subject"] not in actors and item["kind"] != "intention":
                continue
            add(
                "draft",
                dict(
                    **{k: item[k] for k in ("id", "kind", "summary", "cue", "effect", "stop")},
                    subject=person(item["subject"]),
                    outcome=marks.get(item["id"]),
                    earliest=clock(item["start"]) if item["start"] else "",
                    expires=clock(item["expires"]) if item["expires"] else "",
                    evidence=[
                        dict(quote=r["quote"], at=clock(r["ts"])) for r in item["evidence"][-2:]
                    ],
                ),
            )
        shown = []
        pending = [dict(c, id=-i) for i, c in enumerate(job["cards"], 1) if c["profile_key"]]
        replaced = {t for c in pending for t in c["supersedes"]}
        for p in [*reversed(pending), *profiles]:
            if omit.intersection(p["reporter_ids"]):
                continue
            if p["id"] in replaced or not set(p["subject_ids"]) <= actors:
                continue
            if add(
                "known_profiles",
                dict(
                    id=p["id"],
                    subject_ids=[person(u) for u in p["subject_ids"]],
                    profile_key=p["profile_key"],
                    what=p["what"],
                    confidence=p["confidence"],
                    when=p.get("when", ""),
                    expires=clock(p["expires_at"]) if p.get("expires_at") else "",
                ),
            ):
                shown.append(p)
        for a in [*job["aliases"], *aliases]:
            uid = a.get("subject_id") or a["subject_open_id"]
            if omit:
                refs = a["evidence"] if "subject_id" in a else json.loads(a["evidence"])
                if any(e.get("reporter_id") in omit for e in refs):
                    continue
            if uid in actors:
                add(
                    "known_aliases",
                    dict(subject_id=person(uid), alias=a["alias"], status=a["status"]),
                )
        historical = []
        for row in history:
            if row["sender_open_id"] not in actors:
                continue
            view = dict(
                id=f"M{row['id']}",
                at=clock(row["ts"]),
                speaker=person(row["sender_open_id"]),
                text=row["text"],
            )
            if add("history", view):
                historical.append(dict(view, mid=row["id"], ts=row["ts"], historical=True))

        left = budget - len(encode(payload))
        events = []
        for row in rows:
            mid = row["id"]
            off = row["start_offset"]
            fact_offset = job["fact_offset"] if mid == job.get("partial") else 0
            assistant = row["role"] == "assistant"
            # An old partial fact can overlap an unprocessed reflection. Split at
            # that exact boundary so neither consumer sees duplicate evidence.
            text = row["text"]
            cut = off < fact_offset and len(text) + off > fact_offset
            if cut:
                text = text[: fact_offset - off]
            dream = row["parent"].get("dream")
            view = dict(
                id=f"M{mid}",
                mid=mid,
                at=clock(row["ts"]),
                speaker="assistant" if assistant else person(row["sender_open_id"]),
                name=spoken_name(row["sender_name"], row["sender_open_id"])[:80],
                mentions=[
                    dict(person=person(m["open_id"]), name=m.get("name", "")[:80])
                    for m in row["mentions"]
                    if m.get("open_id")
                ],
                source=row["source"],
                parent=row["parent"],
                offset=off,
                complete=not cut,
                fact=bool(row["fact"] and off >= fact_offset and not dream),
                legacy=bool(row["legacy"]),
                reflect=bool(row["reflect"]),
                public_allowed=bool(row["allow_public"]),
                diary_eligible=bool(
                    row["allow_public"] and row["reflect"] and start < row["ts"] <= now
                ),
                text=text,
            )
            if events and len(encode(view)) + 1 > left:
                more = True
                break
            if not daily_life.fit_prefix(view, left - 1):
                raise ValueError("cannot fit event metadata")
            payload["events"].append(view)
            left -= len(encode(view)) + 1
            event = dict(view, ts=row["ts"])
            if view["fact"]:
                event["fact_row"] = dict(
                    id=mid,
                    ts=row["ts"],
                    sender_open_id=row["sender_open_id"],
                    mentions=row["mentions"],
                    source_message_id=row["source_message_id"],
                    content=view["text"],
                    start_offset=off,
                    legacy_unverified=bool(row["legacy"]),
                )
            events.append(event)
            if not view["complete"]:
                more = True
                job.update(cursor=mid - 1, offset=off + len(view["text"]))
                break
            job.update(cursor=mid, offset=0)
        payload["final"] = not more
        request = encode(payload)
        if len(request) > budget:
            raise ValueError("life context overflow")
        return (
            prompt,
            request,
            events,
            historical,
            shown,
            {v: k for k, v in people.items()},
            not more,
        )
