"""One private reflection publication per conversation and local cycle."""

import asyncio
import json
import logging
import time
from datetime import date, timedelta

from dafeiyu.domain.reflection import PROMPT, Changes, Hints, apply_changes, encode
from dafeiyu.integrations.feishu_client import UnreviewedInputs
from dafeiyu.repositories.creation_repo import group_context, record_creations
from dafeiyu.repositories.reflection_repo import ReflectionRepository
from dafeiyu.runtime import metrics

log = logging.getLogger("dafeiyu")


class ReflectionService:
    def __init__(self, config, state, db, llm, observer):
        self.config = config
        self.state = state
        self.repo = ReflectionRepository(db)
        self.llm = llm
        self.observer = observer
        self.limit = asyncio.Semaphore(1)
        self.tasks = {}

    @property
    def enabled(self):
        return bool(self.config.long_term_model and self.config.reflection["enabled"])

    def schedule(self, cid, runtime, now=None):
        if not self.enabled:
            return
        task = self.tasks.get(cid)
        if not task or task.done():
            self.tasks[cid] = runtime.spawn(self.run(cid, now, independent=True))

    async def _with_review_wait(self, cid, stage, operation, *args, **kwargs):
        # Retry only the blocked step, never the budget reservation or model call as a unit.
        for delay in (0.25, 0.5, 1.0):
            try:
                return await operation(*args, **kwargs)
            except UnreviewedInputs:
                metrics.info(
                    "reflection waiting conversation=%d stage=%s reason=unreviewed_inputs delay=%s",
                    cid,
                    stage,
                    delay,
                )
                await asyncio.sleep(delay)
        return await operation(*args, **kwargs)

    async def run(self, cid, now=None, *, independent=False):
        if not self.enabled or (self.config.daily_life_enabled and not independent):
            return False
        opts = self.config.reflection
        async with self.limit:
            ts = time.time() if now is None else now
            day, hour = self.state.local_date_hour(ts)
            cycle = day
            try:
                if not await self.observer.conversation_repo.is_active_group(cid):
                    return False
                if hour < opts["hour"]:
                    cycle = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
                if not await asyncio.to_thread(self.repo.pending, cid, cycle, day):
                    return False
                await self.observer.flush_observer_buffer(cid)
                if self.observer.runtime.input_pending(cid):
                    return False
                job = await self._with_review_wait(
                    cid, "begin", asyncio.to_thread, self.repo.begin, cid, cycle, day, ts, opts
                )
                if not job:
                    return False
                started = time.monotonic()
                prompt, payload, events, done = await asyncio.to_thread(self._prepare, cid, job)
                await self._with_review_wait(
                    cid,
                    "before_model",
                    self.observer.message_repo.check_inputs,
                    cid,
                    job["visibility"],
                    public=True,
                )
                raw = await asyncio.wait_for(
                    self.llm.chat_json(
                        [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": payload},
                        ],
                        max_tokens=opts["max_output_tokens"],
                        temperature=0.2,
                        reflection=True,
                        response_schema=Changes.model_json_schema(),
                        prompt_cache_key=f"dafeiyu:reflection:{cid}",
                    ),
                    timeout=opts["timeout_sec"],
                )
                job["draft"] = apply_changes(
                    raw,
                    job["draft"],
                    events,
                    job["people"],
                    job["frozen"],
                    self.config.proactive_tz_offset_hours,
                )
                finished = time.time() if now is None else now
                await self._with_review_wait(
                    cid,
                    "checkpoint",
                    asyncio.to_thread,
                    self.repo.checkpoint,
                    cid,
                    job,
                    done,
                    finished,
                    self.state.local_date_hour(finished)[0],
                )
                metrics.info(
                    "reflection conversation=%d cycle=%s calls=%d done=%s cursor=%d target=%d items=%d ms=%d",
                    cid,
                    job["cycle"],
                    job["calls"],
                    done,
                    job["cursor"],
                    job["until"],
                    len(job["draft"]),
                    1000 * (time.monotonic() - started),
                )
                return done
            except UnreviewedInputs:
                metrics.info("reflection deferred conversation=%d reason=unreviewed_inputs", cid)
                return False
            except Exception as exc:
                log.warning("reflection failed conversation=%d error=%s", cid, type(exc).__name__)
                return False

    def _prepare(self, cid, job):
        budget = self.config.reflection["max_context_chars"]
        prompt = (
            PROMPT + "\n固定人格（仅供理解角色，不可修改）：\n" + self.config.persona_style_prompt
        )
        people = job["people"]
        inverse = {v: k for k, v in people.items()}

        def person(uid):
            if not uid:
                return ""
            if uid not in inverse:
                label = f"P{len(people) + 1}"
                people[label] = uid
                inverse[uid] = label
            return inverse[uid]

        rows, more = self.repo.batch(cid, job, budget)
        if not rows:
            raise ValueError("empty reflection batch")
        actors = {r["sender_open_id"] for r in rows if r["role"] == "user"}
        for r in rows:
            person(r["sender_open_id"])
        payload = {
            "now": self.state.format_local_clock(job["frozen"]),
            "draft": [],
            "profiles": [],
            "history": [],
            "events": [],
            "final": False,
        }

        def remaining():
            return budget - len(prompt) - len(encode(payload))

        for item in job["draft"]:
            if item["subject"] and item["subject"] not in actors and item["kind"] != "intention":
                continue
            view = {k: item[k] for k in ("id", "kind", "summary", "cue", "effect", "stop")}
            view.update(
                subject=person(item["subject"]),
                outcome=job["outcomes"].get(item["id"]),
                earliest=self.state.format_local_clock(item["start"]) if item["start"] else "",
                expires=self.state.format_local_clock(item["expires"]) if item["expires"] else "",
                evidence=[
                    {"quote": r["quote"], "at": self.state.format_local_clock(r["ts"])}
                    for r in item["evidence"][-2:]
                ],
            )
            if remaining() - len(encode(view)) > budget // 2:
                payload["draft"].append(view)
        for row in self.repo.profiles(cid, job["frozen"], job["until"]):
            subjects = json.loads(row["subject_ids"])
            if subjects and set(subjects) <= actors:
                profile = {"subjects": [person(x) for x in subjects], "fact": row["what"]}
                if remaining() - len(encode(profile)) > budget // 2:
                    payload["profiles"].append(profile)
        events = []
        for row in self.repo.history(cid, job):
            if row["sender_open_id"] not in actors:
                continue
            h = dict(
                id=f"M{row['id']}",
                speaker=person(row["sender_open_id"]),
                at=self.state.format_local_clock(row["ts"]),
                text=row["text"],
            )
            if remaining() - len(encode(h)) < budget * 0.7:
                break
            payload["history"].append(h)
            events.append(dict(h, mid=row["id"], ts=row["ts"], historical=True))
        left = remaining()
        for row in rows:
            event = dict(
                id=f"M{row['id']}",
                at=self.state.format_local_clock(row["ts"]),
                speaker=person(row["sender_open_id"]) if row["role"] == "user" else "assistant",
                source=row["source"],
                offset=job["offset"],
                complete=True,
                text=row["text"],
            )
            size = len(encode(event)) + 1
            if size > left:
                if payload["events"]:
                    more = True
                    break
                event["complete"] = False
                while len(encode(event)) + 1 > left and event["text"]:
                    event["text"] = event["text"][: len(event["text"]) // 2]
                if not event["text"]:
                    raise ValueError("reflection context too small")
                more = True
                job.update(cursor=row["id"] - 1, offset=job["offset"] + len(event["text"]))
            else:
                job.update(cursor=row["id"], offset=0)
            payload["events"].append(event)
            events.append(dict(event, mid=row["id"], ts=row["ts"]))
            left -= size
            if not event["complete"]:
                break
        if len(payload["events"]) == len(rows) and not job["offset"] and more:
            # LIMIT or a byte budget may have landed exactly at the end.
            more = bool(self.repo.batch(cid, job, 1)[0])
        payload["final"] = not more
        if remaining() < 0:
            raise ValueError("reflection context overflow")
        return prompt, encode(payload), events, not more

    async def candidates(self, cid, speakers, query="", *, invite=False):
        private = self.enabled and self.config.reflection["use_in_chat"]
        cards = self.config.feishu_campaigns_enabled and bool(query)
        if not speakers or not (private or cards):
            return None
        try:
            now = time.time()
            if private:
                items, updates, version = await asyncio.to_thread(
                    self.repo.context, cid, speakers, now
                )
            else:
                # Approved public names are independent of the private model.
                # No private suggestions, source excerpts or prompts cross this boundary.
                state = await asyncio.to_thread(self.repo.current, cid)
                items, updates, version = [], {}, state.get("version", 0)
            if self.config.daily_life_enabled or cards:
                extras, changes = await asyncio.to_thread(
                    group_context,
                    self.repo.db,
                    cid,
                    items,
                    version,
                    query,
                    now,
                    invite,
                    self.config,
                )
                if changes is None:
                    items = [i for i in items if i["subject"]]
                elif self.config.daily_life_enabled:
                    updates[""] = changes
                items = extras + items
            # Personal suggestions are never passed between speakers in a mixed batch.
            selected = []
            for item in sorted(items, key=lambda i: (i["kind"] != "boundary", not i["subject"])):
                if item["subject"] and (len(speakers) != 1 or item["subject"] not in updates):
                    continue
                selected.append(item)
                if len(selected) >= 10:
                    break
            if selected:
                subjects = {i["subject"] for i in selected}
                return Hints(
                    selected, {s: u for s, u in updates.items() if s in subjects}, now, version
                )
            return None
        except Exception as exc:
            log.warning("reflection read failed conversation=%d error=%s", cid, type(exc).__name__)
            return None

    async def check_version(self, cid, version):
        if not self.enabled or not self.config.reflection["use_in_chat"]:
            return False
        state = await asyncio.to_thread(self.repo.current, cid)
        return state.get("version", 0) == version

    async def record(self, cid, ids, reason, *, version=None):
        if reason == "uncertain":
            if any(k.startswith("CN") for k in ids) and not self.config.feishu_campaigns_enabled:
                raise ValueError("campaign use disabled")
            if any(not k.startswith("CN") for k in ids) and not (
                self.enabled and self.config.reflection["use_in_chat"]
            ):
                raise ValueError("reflection use disabled")
        creations = [rid for rid in ids if rid.startswith(("C", "I"))]
        if creations:
            if (
                reason == "uncertain"
                and not self.config.daily_life_enabled
                and any(not k.startswith("CN") for k in creations)
            ):
                raise ValueError("creation use disabled")
            await asyncio.to_thread(
                record_creations,
                self.repo.db,
                cid,
                creations,
                reason,
                time.time(),
                version,
                scope=[self.config.feishu_app_id, self.config.feishu_tenant_key],
            )
            ids = [rid for rid in ids if rid not in creations]
        if ids:
            try:
                await asyncio.to_thread(self.repo.mark, cid, ids, reason, version=version)
                metrics.info("reflection outcome conversation=%d items=%d", cid, len(ids))
            except Exception as exc:
                log.warning(
                    "reflection mark failed conversation=%d error=%s", cid, type(exc).__name__
                )
                if reason == "uncertain":
                    raise

    async def resolve(self, cid, hints, subjects):
        if not hints or not hints.reviewed:
            return "", ()
        if (
            any(i["id"].startswith("CN") for i in hints.used)
            and not self.config.feishu_campaigns_enabled
        ):
            return "", ()
        if any(not i["id"].startswith("CN") for i in hints.used) and not (
            self.enabled and self.config.reflection["use_in_chat"]
        ):
            return "", ()
        if hints.used or any(hints.updates.values()):
            try:
                if not await asyncio.to_thread(self.repo.reviewed, cid, hints):
                    return "", ()
            except Exception as exc:
                log.warning(
                    "reflection review failed conversation=%d error=%s", cid, type(exc).__name__
                )
                return "", ()
        if not self.config.daily_life_enabled and any(
            "creation" in i and not i["id"].startswith("CN") for i in hints.used
        ):
            return "", ()
        return hints.guidance(subjects)
