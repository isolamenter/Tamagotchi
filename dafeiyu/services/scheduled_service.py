from __future__ import annotations

import asyncio
import json
import logging
import time

from dafeiyu.domain.consolidation import DiaryNotReady
from dafeiyu.domain.reply import GeneratedReply
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.sqlite import run_io
from dafeiyu.repositories.visibility import attribution_names, publication_blocked, put, revision
from dafeiyu.services.delivery import NARRATION_TIMEOUT_SEC

log = logging.getLogger("dafeiyu")
DELIVERY_RESERVE_SEC = 2


class ScheduledService:
    """Independent daily jobs; only final delivery holds the conversation lock."""

    def __init__(
        self,
        config,
        runtime,
        state_domain,
        conversations,
        system,
        identities,
        autonomous,
        publication,
    ):
        self.config, self.runtime, self.state_domain = config, runtime, state_domain
        self.conversations, self.system, self.identities = conversations, system, identities
        self.autonomous = autonomous
        self.publication = publication
        self.locks: dict[tuple[int, str], asyncio.Lock] = {}
        self.dream_limit = asyncio.Semaphore(1)

    def _lock(self, cid: int, kind: str) -> asyncio.Lock:
        return self.locks.setdefault((cid, kind), asyncio.Lock())

    def _in_window(self, event: dict, date: str, now: float) -> bool:
        local = self.state_domain.local_time(now)
        return (
            not self.state_domain.is_weekend_rest(now)
            and self.state_domain.local_date_hour(now)[0] == date
            and 0
            <= local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec - event["hour"] * 3600
            <= self.config.scheduled_grace_sec
        )

    def _time_for_narration(self, event: dict, date: str) -> bool:
        # Spend time on optional speech only if the full request timeout fits.
        # Keep the remaining time for the final permission checks and send.
        now = time.time()
        if not self._in_window(event, date, now):
            return False
        local = self.state_domain.local_time(now)
        elapsed = local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec + now % 1
        end = min(86400, event["hour"] * 3600 + self.config.scheduled_grace_sec)
        return end - elapsed > NARRATION_TIMEOUT_SEC + DELIVERY_RESERVE_SEC

    async def _load(self, cid: int, kind: str, date: str) -> dict:
        raw = await self.system.get_sys_cache(f"scheduled:{cid}:{kind}")
        job = json.loads(raw) if raw else None
        if job is None or job["date"] != date:
            return {
                "date": date,
                "until_id": 0,
                "last_attempt": 0,
                "status": "pending",
                "visibility": await self.autonomous.messages.visibility_revision(cid),
            }
        return job

    async def status(self, cid: int) -> dict:
        result = {}
        for kind in ("dream", "diary"):
            raw = await self.system.get_sys_cache(f"scheduled:{cid}:{kind}")
            if raw:
                job = json.loads(raw)
                result[kind] = {
                    key: job[key] for key in ("date", "status", "last_attempt", "until_id")
                }
        return result

    async def _save(self, cid: int, kind: str, job: dict) -> None:
        def save():
            with self.conversations.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if job.get("visibility", 0) != revision(conn, cid):
                    raise DiaryNotReady("素材权限已变化")
                put(conn, f"scheduled:{cid}:{kind}", job)

        await run_io(save)

    def _skip(self, cid: int, kind: str, reason: str) -> tuple[bool, bool]:
        log.info("scheduled skipped conversation=%d kind=%s reason=%s", cid, kind, reason)
        return True, False

    async def _prepare(
        self, cid: int, event: dict, date: str, job: dict, *, automatic=False
    ) -> bool:
        if event["kind"] == "dream":
            # Bound expensive preparation without holding any conversation lock.
            async with self.dream_limit:
                if automatic and (
                    not self._in_window(event, date, time.time())
                    or self.runtime.chat_pending_messages.get(cid)
                ):
                    self._skip(cid, event["kind"], "preparation_admission_changed")
                    return False
                await self._prepare_content(cid, event, date, job, automatic=automatic)
        else:
            await self._prepare_content(cid, event, date, job, automatic=automatic)
        return True

    async def _check_publication(self, cid, kind, job):
        def allowed():
            with self.conversations.db.connect() as conn:
                if job.get("visibility", 0) != revision(conn, cid) or publication_blocked(
                    conn, cid
                ):
                    return False
                return not any(
                    name in (job.get("text") or "") or name in (job.get("image_prompt") or "")
                    for name in attribution_names(conn, cid)
                )

        if not await run_io(allowed):
            raise DiaryNotReady("使用范围已变化，停止发布")
        guard = job.get("publication")
        if guard and (
            not self.config.daily_life_enabled
            or guard["kind"] != kind
            or guard["date"] != job["date"]
            or not await self.publication.valid(cid, guard)
        ):
            # A revoked story and its image must never be detached and reused.
            if kind == "diary":
                await asyncio.to_thread(self.publication.repo.revoke_diary, cid, guard)
            for key in ("text", "image_key", "image_prompt", "publication", "audio"):
                job.pop(key, None)
            job["status"] = "skipped"
            await self._save(cid, kind, job)
            raise DiaryNotReady("素材已变更或停止公开，本期不再发送")
        if not await self.conversations.is_active_group(cid) or self.runtime.input_pending(cid):
            raise DiaryNotReady("群聊不可用或有新消息待核对")

    async def _prepare_content(
        self, cid: int, event: dict, date: str, job: dict, *, automatic=False
    ) -> None:
        kind = event["kind"]
        # Never reuse the audio embedded in a previous attempt. narration() owns
        # the expiring cache and checks the current voice, text and permissions.
        job.pop("audio", None)
        if job["status"] == "skipped":
            raise DiaryNotReady("今天没有可发送的内容")
        if job.get("writing_calls") and not self.config.daily_life_enabled and not job.get("text"):
            raise DiaryNotReady("当前写作模式已变化，请等待下一周期")
        await self._check_publication(cid, kind, job)
        if kind == "diary":
            diary = await self.identities.diary(cid, date)
            if diary is None:
                raise DiaryNotReady("今天的每日整理尚未产生日记，或没有合适内容")
            job.update(text=diary["text"], mode="normal", image_key="", example_ids=[])
            job["refs"] = [e["message_id"] for e in diary.get("evidence", []) if "message_id" in e]
            if diary.get("publication"):
                job.update(publication=diary["publication"], until_id=diary["publication"]["until"])
                await self._check_publication(cid, kind, job)
        elif self.config.daily_life_enabled:
            if job.get("text") and not job.get("publication"):
                # An unfiltered legacy dream cannot be published as a linked one.
                raise DiaryNotReady("当前写作模式已变化，请等待下一周期")
            if not job.get("text"):
                now = time.time()
                if job.get("writing_calls", 0) >= 3 or job.get("retry", 0) > now:
                    raise DiaryNotReady("本期写作次数已用完或尚在等待重试")
                job.update(writing_calls=job.get("writing_calls", 0) + 1, retry=now + 60)
                await self._save(cid, kind, job)
                draft = await self.publication.dream(cid, date)
                if draft is None:
                    job["status"] = "skipped"
                    await self._save(cid, kind, job)
                    raise DiaryNotReady("本期没有合适的梦境")
                job.update(draft)
                await self._save(cid, kind, job)
                await self._check_publication(cid, kind, job)
        elif not job.get("text"):
            recent_rows = await self.autonomous.messages.recent_messages(cid, limit=30)
            restricted = await self.autonomous.messages.restricted_publication(cid)
            human_recent = (
                []
                if restricted
                else [
                    r
                    for r in recent_rows
                    if r.get("role") == "user" and r.get("content_kind") in ("text", "post")
                ][-10:]
            )
            dream_query = (
                "\n".join(
                    (r.get("content") or "").strip()
                    for r in human_recent
                    if (r.get("content") or "").strip()
                )[-600:]
                or event["instruction"]
            )
            dream_subjects = {r["sender_open_id"] for r in human_recent if r.get("sender_open_id")}
            dream_subjects.update(
                m["open_id"]
                for r in human_recent
                for m in (r.get("mentions") or ())
                if isinstance(m, dict) and m.get("open_id")
            )
            prev_dreams = await self.autonomous.messages.recent_assistant_messages(
                cid, sources=("dream",), limit=2
            )
            avoid_repeat = ""
            if prev_dreams:
                snippets = "\n".join(
                    f"- {(row.get('content') or '').strip()[:120]}" for row in prev_dreams
                )
                avoid_repeat = (
                    "\n【近期已讲过的梦境（请换全新场景与意象，避免重复套路）】\n" + snippets
                )
            prompt = (
                self.config.scheduled_event_prompt.format(
                    event_name=event["name"],
                    scheduled_hour=event["hour"],
                    instruction=event["instruction"],
                )
                + "\n"
                + event.get("extra_prompt", "")
                + avoid_repeat
            )
            reply, ids = await asyncio.wait_for(
                self.autonomous.prepare_reply(
                    cid,
                    prompt,
                    dream_query,
                    max_tokens=self.config.scheduled_max_tokens,
                    temperature=self.config.dream_temperature,
                    subject_ids=dream_subjects or None,
                    include_visual_spec=True,
                    isolated=restricted,
                    visibility_revision=job.get("visibility", 0),
                ),
                timeout=self.config.settings["autonomous"]["scheduled_generation_timeout_sec"],
            )
            job.update(
                text=reply.text,
                mode=reply.mode,
                image_prompt=reply.image_prompt,
                image_key="",
                example_ids=list(ids),
            )
            # Save the text before optional image work, including across cancellation/restart.
            await self._save(cid, kind, job)
        if kind == "dream" and not job.get("image_done"):
            scene = job.get("image_prompt") or ("" if job.get("publication") else job["text"])
            if (
                scene
                and event.get("gen_image")
                and self.config.card_enabled
                and self.config.image_model
            ):
                await self._check_publication(cid, kind, job)

                async def image():
                    content = await self.autonomous.llm.generate_image(scene)
                    if content:
                        await self._check_publication(cid, kind, job)
                        return await self.autonomous.delivery.feishu.upload_image(content)
                    return ""

                try:
                    job["image_key"] = (
                        await asyncio.wait_for(image(), timeout=self.config.card_image_timeout_sec)
                        or ""
                    )
                except DiaryNotReady:
                    raise
                except Exception as exc:
                    log.warning(
                        "dream image preparation failed conversation=%d error=%s",
                        cid,
                        type(exc).__name__,
                    )
            job["image_done"] = True
        if guard := job.get("publication"):
            selected = [guard["offered"][key] for key in guard["used"]]
            refs = {ref for item in selected for ref in item["refs"]}
            refs.update(
                item["creation"]
                for item in selected
                if (item.get("creation") or "").startswith("CN")
            )
            job["refs"] = sorted(refs, key=lambda ref: (isinstance(ref, str), ref))
        if self.config.card_enabled and self.config.tts_model and self.config.tts_voice:
            await self._check_publication(cid, kind, job)
            if not automatic or self._time_for_narration(event, date):
                try:
                    # Bound all optional preparation, including eligibility and cache reads.
                    async with asyncio.timeout(NARRATION_TIMEOUT_SEC):
                        job["audio"] = await self.autonomous.delivery.narration(
                            cid, job["text"], visibility_revision=job.get("visibility", 0)
                        )
                except TimeoutError:
                    log.warning("scheduled narration timed out conversation=%d", cid)
        job["status"] = "ready"
        await self._save(cid, kind, job)

    async def _deliver(self, cid, chat_id, event, date, job, *, mark_date, automatic=False):
        kind = event["kind"]
        # A crash after this durable guard must never cause an automatic duplicate.
        job["status"] = "sending"
        await self._save(cid, kind, job)
        try:
            await self._check_publication(cid, kind, job)
        except Exception:
            if job["status"] == "sending":
                job["status"] = "ready"
                await self._save(cid, kind, job)
            raise
        if (
            job.get("publication") and self.state_domain.local_date_hour(time.time())[0] != date
        ) or (automatic and not self._in_window(event, date, time.time())):
            job["status"] = "ready"
            await self._save(cid, kind, job)
            self._skip(cid, kind, "admission_changed_before_send")
            if not automatic:
                raise DiaryNotReady("已过期，停止发送")
            return None
        try:
            result = await self.autonomous.send_reply(
                cid,
                chat_id,
                GeneratedReply(job["text"], job["mode"]),
                source=kind,
                extra_state={
                    **({event["state_key"]: date} if mark_date else {}),
                    "last_proactive_topic": job.get("topic") or event["name"],
                    "last_proactive_answered": False,
                },
                example_ids=frozenset(job.get("example_ids", [])),
                image_key=job.get("image_key", ""),
                audio=job.get("audio"),
                visibility_revision=job.get("visibility", 0),
                refs=job.get("refs", []),
            )
        except DeliveryRejected:
            job["status"] = "ready"
            await self._save(cid, kind, job)
            raise
        except BaseException:
            # Includes cancellation while the remote result is unknown. On restart,
            # a durable 'sending' state is treated just like 'uncertain'.
            job["status"] = "uncertain"
            await self._save(cid, kind, job)
            raise
        if job.get("publication"):
            await self.publication.published(cid, job)
        job["status"] = "sent" if mark_date else "ready"
        await self._save(cid, kind, job)
        log.info(
            "scheduled sent conversation=%d kind=%s date=%s marked=%s", cid, kind, date, mark_date
        )
        return result

    async def speak(self, cid, chat_id, event, date, *, mark_date=True):
        """Explicit GM operation bypasses automatic admission gates, not uncertain sends."""
        if not await self.conversations.is_active_group(cid, chat_id):
            raise DiaryNotReady("群聊不可用")
        async with self._lock(cid, event["kind"]):
            job = await self._load(cid, event["kind"], date)
            if job["status"] in {"sending", "uncertain"}:
                raise ValueError("发送状态不明，请先核对群聊记录；停止重复发送")
            if not mark_date:
                job["last_attempt"] = time.time()
            await self.autonomous.observer.flush_observer_buffer(cid)
            await self._prepare(cid, event, date, job)
            async with self.runtime.chat_lock(cid):
                await self.autonomous.observer.flush_observer_buffer(cid)
                return await self._deliver(cid, chat_id, event, date, job, mark_date=mark_date)

    async def maybe_publish(self, cid: int, chat_id: str) -> tuple[bool, bool]:
        """Returns (handled, sent); an unavailable diary leaves ordinary chat available."""
        if not await self.conversations.is_active_group(cid, chat_id):
            return True, False
        now = time.time()
        date, _ = self.state_domain.local_date_hour(now)
        state = await self.conversations.load_conversation_state(cid)
        for event in self.config.scheduled_events:
            if self._in_window(event, date, now) and state[event["state_key"]] != date:
                return await self._maybe_event(cid, chat_id, event, date)
        return False, False

    async def _maybe_event(self, cid, chat_id, event, date) -> tuple[bool, bool]:
        kind = event["kind"]
        lock = self._lock(cid, kind)
        if lock.locked():
            return self._skip(cid, kind, "job_busy")
        async with lock:
            job = await self._load(cid, kind, date)
            if job["status"] == "skipped" or (
                not job.get("text") and job.get("writing_calls", 0) >= 3
            ):
                return False, False
            if job["status"] in {"sending", "uncertain", "sent"}:
                return self._skip(cid, kind, job["status"])
            diary = await self.identities.diary(cid, date) if kind == "diary" else None
            if kind == "diary" and diary is None:
                return False, False
            state = await self.conversations.load_conversation_state(cid)
            if self.runtime.chat_pending_messages.get(cid) or self.runtime.chat_lock(cid).locked():
                return self._skip(cid, kind, "direct_reply_busy")
            if time.time() - job["last_attempt"] < 60:
                return self._skip(cid, kind, "backoff")
            direct_reply_ts = state["last_reply_ts"]
            await self.autonomous.observer.flush_observer_buffer(cid)
            job["last_attempt"] = time.time()
            await self._save(cid, kind, job)
            try:
                if not self._in_window(event, date, time.time()):
                    return self._skip(cid, kind, "window_closed")
                if self.runtime.chat_pending_messages.get(cid):
                    return self._skip(cid, kind, "direct_reply_pending")
                if not await self._prepare(cid, event, date, job, automatic=True):
                    return True, False
                # Nothing slow that creates content is allowed inside chat_lock.
                if (
                    self.runtime.chat_pending_messages.get(cid)
                    or self.runtime.chat_lock(cid).locked()
                ):
                    return self._skip(cid, kind, "direct_reply_busy")
                async with self.runtime.chat_lock(cid):
                    await self.autonomous.observer.flush_observer_buffer(cid)
                    state = await self.conversations.load_conversation_state(cid)
                    if not self._in_window(event, date, time.time()):
                        return self._skip(cid, kind, "window_closed")
                    if state["last_reply_ts"] != direct_reply_ts:
                        return self._skip(cid, kind, "conversation_changed")
                    if state[event["state_key"]] == date:
                        return self._skip(cid, kind, "already_sent")
                    if self.runtime.chat_pending_messages.get(cid):
                        return self._skip(cid, kind, "direct_reply_pending")
                    result = await self._deliver(
                        cid,
                        chat_id,
                        event,
                        date,
                        job,
                        mark_date=True,
                        automatic=True,
                    )
                    return True, result is not None
            except DiaryNotReady:
                return self._skip(cid, kind, "publication_not_ready")
            except Exception as exc:
                log.warning(
                    "scheduled attempt failed conversation=%d kind=%s error=%s",
                    cid,
                    kind,
                    type(exc).__name__,
                )
                return True, False
