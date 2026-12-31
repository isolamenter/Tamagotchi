"""Conversation-local reflection snapshots and checkpoints in schema 3."""

import json
import time

from dafeiyu.domain.reflection import active, encode
from dafeiyu.integrations.feishu_client import UnreviewedInputs
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.sqlite import Database
from dafeiyu.repositories.visibility import (
    CONTEXT,
    MEMORY_VISIBLE,
    ORIGINAL,
    can_follow,
    publication_blocked,
    revision,
)

HUMAN = f"""{ORIGINAL} AND role='user' AND source IN ('direct','observer') AND sender_open_id!=''
 AND content_kind IN ('text','post') AND length(trim(evidence_text))>0"""
ELIGIBLE = f"(({HUMAN}) OR ({CONTEXT} AND role='assistant' AND source IN ('direct','proactive')))"


def read(conn, key):
    row = conn.execute("SELECT val FROM sys_cache WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else {}


def write(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO sys_cache(key,val) VALUES(?,?)", (key, encode(value)))


def reserve_reflection_call(conn, cid, job, day, now, opts):
    """Independent and linked reviews spend the same per-group calendar budget."""
    key = f"life_budget:{cid}"
    budget = read(conn, key)
    calls = max(
        budget["calls"] if budget.get("day") == day else 0,
        job.get("calls", 0) if job.get("day") == day else 0,
    )
    if calls >= opts["max_calls_per_day"] or now < job.get("retry", 0):
        return False
    job.update(day=day, calls=calls + 1, retry=now + opts["retry_sec"])
    write(conn, key, dict(format=1, day=day, calls=calls + 1))
    return True


class ReflectionRepository:
    def __init__(self, db: Database):
        self.db = db

    def pending(self, cid, cycle, day):
        with self.db.connect() as conn:
            state = read(conn, f"reflection:{cid}")
            if state and (state["cycle"] >= cycle or state.get("finished") == day):
                return False
            if not state and cycle != day:
                return bool(read(conn, f"reflection_job:{cid}"))
            return True

    def current(self, cid):
        with self.db.connect() as conn:
            return read(conn, f"reflection:{cid}")

    def begin(self, cid, cycle, day, now, opts):
        key = f"reflection_job:{cid}"
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not active_group(conn, cid):
                return None
            if publication_blocked(conn, cid):
                raise UnreviewedInputs("unreviewed inputs")
            state = read(conn, f"reflection:{cid}")
            job = read(conn, key)
            if not job:
                if state.get("cycle", "") >= cycle or state.get("finished") == day:
                    return None
                start = state.get("until", 0)
                cutoff = 0 if state else now - 86400
                end = conn.execute(
                    "SELECT COALESCE(MAX(id),0) FROM messages WHERE conversation_id=?", (cid,)
                ).fetchone()[0]
                if not conn.execute(
                    f"SELECT 1 FROM messages WHERE conversation_id=? AND id>? AND id<=? AND ts>=? AND {HUMAN} LIMIT 1",
                    (cid, start, end, cutoff),
                ).fetchone():
                    state.update(cycle=cycle, until=end, items=active(state.get("items", []), now))
                    write(conn, f"reflection:{cid}", state)
                    return None
                job = dict(
                    cycle=cycle,
                    version=state.get("version", 0),
                    until=end,
                    cursor=start,
                    outcomes=read(conn, f"reflection_marks:{cid}"),
                    offset=0,
                    cutoff=cutoff,
                    frozen=now,
                    draft=active(state.get("items", []), now),
                    step=0,
                    people={},
                )
            if not reserve_reflection_call(conn, cid, job, day, now, opts):
                return None
            job["visibility"] = revision(conn, cid)
            write(conn, key, job)
            return job

    def checkpoint(self, cid, job, done, now, finished_day):
        key = f"reflection_job:{cid}"
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = read(conn, key)
            state = read(conn, f"reflection:{cid}")
            if (
                not active_group(conn, cid)
                or job.get("visibility", 0) != revision(conn, cid)
                or not current
                or any(current[k] != job[k] for k in ("cycle", "step", "calls", "day", "until"))
                or state.get("version", 0) != job["version"]
            ):
                raise ValueError("stale reflection")
            if publication_blocked(conn, cid):
                raise UnreviewedInputs("unreviewed inputs")
            if not done:
                job.update(step=job["step"] + 1, retry=0)
                write(conn, key, job)
                return
            self.publish(conn, cid, job, now, finished_day)
            conn.execute("DELETE FROM sys_cache WHERE key=?", (key,))

    @staticmethod
    def publish(conn, cid, job, now, finished_day):
        """Switch versions on the same transaction as any linked changes."""
        state = read(conn, f"reflection:{cid}")
        if state.get("version", 0) != job["version"]:
            raise ValueError("stale reflection")
        marks = read(conn, f"reflection_marks:{cid}")
        # A new id for the same proposal must not erase a concurrent opt-out.
        blocked = {
            (i["subject"], i["kind"], i["summary"])
            for i in state.get("items", [])
            if i["id"] in marks
        }
        items = [
            i
            for i in active(job["draft"], now)
            if i["id"] not in marks and (i["subject"], i["kind"], i["summary"]) not in blocked
        ]
        write(
            conn,
            f"reflection:{cid}",
            dict(
                cycle=job["cycle"],
                finished=finished_day,
                until=job["until"],
                version=job["version"] + 1,
                items=items,
            ),
        )
        conn.execute(
            "DELETE FROM sys_cache WHERE key IN (?,?)",
            (f"reflection_marks:{cid}", f"reflection_checks:{cid}"),
        )

    def batch(self, cid, job, limit):
        with self.db.connect() as conn:
            rows = conn.execute(
                f"""SELECT id,ts,role,sender_open_id,source,
                substr(CASE WHEN role='user' THEN evidence_text ELSE content END,
                       CASE WHEN id=? THEN ? ELSE 1 END,?) AS text
                FROM messages WHERE conversation_id=? AND id>? AND id<=? AND ts>=? AND {ELIGIBLE}
                ORDER BY id LIMIT 501""",
                (
                    job["cursor"] + 1,
                    job["offset"] + 1,
                    limit + 1,
                    cid,
                    job["cursor"],
                    job["until"],
                    job["cutoff"],
                ),
            )
            result = []
            size = 0
            for row in rows:
                result.append(dict(row))
                size += len(row["text"])
                if size > limit:
                    break
            return result, len(result) == 501 or size > limit

    def history(self, cid, job):
        # Only human originals can corroborate an observation from a previous day.
        if not job["cursor"]:
            return []
        with self.db.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    f"""SELECT id,ts,sender_open_id,source,substr(evidence_text,1,240) AS text
                FROM messages WHERE conversation_id=? AND id<=? AND ts>=? AND {HUMAN}
                ORDER BY id DESC LIMIT 60""",
                    (cid, job["cursor"], max(job["cutoff"], job["frozen"] - 30 * 86400)),
                )
            ]

    def profiles(self, cid, now, until):
        with self.db.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    f"""SELECT subject_ids,what FROM memories
                WHERE conversation_id=? AND {MEMORY_VISIBLE} AND origin='daily' AND kind='reality' AND profile_key!=''
                AND source_until_id<=? AND confidence='confirmed' AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at>?)
                ORDER BY id DESC LIMIT 80""",
                    (cid, until, now),
                )
            ]

    def mark(self, cid, ids, reason, *, version: int | None = None):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            state = read(conn, f"reflection:{cid}")
            key = f"reflection_marks:{cid}"
            marks = read(conn, key)
            valid = {i["id"]: i for i in state.get("items", [])}
            if reason == "uncertain":
                if not active_group(conn, cid) or (
                    version is not None and state.get("version") != version
                ):
                    raise ValueError("inactive group or stale reflection")
                # Reserve the whole selection or nothing. A withdrawal may have arrived
                # after Decision checked the evidence and before Chat finished writing.
                checks = read(conn, f"reflection_checks:{cid}")
                now = time.time()
                for rid in ids:
                    item = valid.get(rid)
                    if (
                        not item
                        or item["kind"] != "intention"
                        or not can_follow(conn, cid, item["subject"])
                        or rid in marks
                        or not item["start"] <= now < item["expires"]
                    ):
                        raise ValueError("personal intention unavailable")
                    since = max(state["until"], checks.get(rid, 0))
                    if conn.execute(
                        f"""SELECT 1 FROM messages WHERE conversation_id=?
                        AND sender_open_id=? AND id>? AND {HUMAN} LIMIT 1""",
                        (cid, item["subject"], since),
                    ).fetchone():
                        raise ValueError("unchecked personal intention updates")
            for rid in ids:
                if rid in valid:
                    if reason == "rejected":
                        if marks.get(rid) == "uncertain":
                            del marks[rid]
                    elif rid not in marks or marks[rid] == "uncertain":
                        marks[rid] = reason
            write(conn, key, marks)

    def reviewed(self, cid, hints):
        """Record checks only for candidates Decision actually saw, never a newer snapshot."""
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            state = read(conn, f"reflection:{cid}")
            if state.get("version", 0) != hints.version:
                return False
            from dafeiyu.repositories.creation_repo import review_creations

            valid = {i["id"] for i in state.get("items", [])}
            marks = read(conn, f"reflection_marks:{cid}")
            if any(i["id"] in marks for i in hints.used):
                return False
            review_creations(conn, cid, hints)
            for rid, mid in hints.dismissed.items():
                if rid in valid:
                    marks[rid] = {"withdrawn": mid}
            if hints.dismissed:
                write(conn, f"reflection_marks:{cid}", marks)
            key = f"reflection_checks:{cid}"
            checks = read(conn, key)
            for rid, item in hints.items.items():
                if rid not in valid:
                    continue
                rows = hints.updates.get(item["subject"])
                if rows:
                    checks[rid] = max(checks.get(rid, 0), max(map(int, rows)))
            write(conn, key, checks)
            return True

    def context(self, cid, speakers, now):
        with self.db.connect() as conn:
            conn.execute("BEGIN")
            state = read(conn, f"reflection:{cid}")
            marks = read(conn, f"reflection_marks:{cid}")
            items = [
                i
                for i in active(state.get("items", []), now)
                if i["id"] not in marks
                and (not i["subject"] or i["subject"] in speakers)
                and (i["kind"] != "intention" or can_follow(conn, cid, i["subject"]))
            ]
            if not items:
                return [], {}, state.get("version", 0)
            updates = {}
            checks = read(conn, f"reflection_checks:{cid}")
            for speaker in {i["subject"] for i in items if i["subject"]}:
                # Never silently omit a possible retraction after the frozen snapshot.
                since = min(
                    max(state["until"], checks.get(i["id"], 0))
                    for i in items
                    if i["subject"] == speaker
                )
                changes = conn.execute(
                    f"""SELECT id,substr(evidence_text,1,1201) FROM messages
                    WHERE conversation_id=? AND sender_open_id=? AND id>? AND {HUMAN} ORDER BY id LIMIT 21""",
                    (cid, speaker, since),
                ).fetchall()
                if len(changes) <= 20 and sum(len(r[1]) for r in changes) <= 1200:
                    updates[speaker] = {str(r[0]): r[1] for r in changes}
            return items, updates, state["version"]
