"""One frozen input range with independent fact and reflection eligibility."""

import json

from dafeiyu.domain.reflection import active
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.creation_repo import load_creations, save_creations
from dafeiyu.repositories.feishu_records import daily_feedback
from dafeiyu.repositories.identity_repo import HUMAN_SOURCES, IdentityRepository, restricted_authors
from dafeiyu.repositories.publication_repo import save_materials
from dafeiyu.repositories.reflection_repo import HUMAN, ReflectionRepository, read, write
from dafeiyu.repositories.visibility import CONTEXT, PUBLIC, publication_blocked, revision

# Both filters apply per message, even when arrival order differs from event time.
FACT = f"""id>:fact_start AND ts>=:fact_cutoff AND {HUMAN_SOURCES}
 AND length(trim(COALESCE(evidence_text,content)))>0"""
REFLECT = f"id>:ref_start AND ts>=:cutoff AND {HUMAN}"
ASSISTANT = f""":allow_assistant AND {CONTEXT} AND id>:ref_start AND ts>=:cutoff AND role='assistant'
 AND source IN ('direct','proactive','diary','dream')"""


def fact_state(conn, cid):
    row = conn.execute(
        "SELECT * FROM consolidation_state WHERE conversation_id=?", (cid,)
    ).fetchone()
    return dict(row) if row else {}


class DailyLifeRepository:
    def __init__(self, db):
        self.db = db

    def outcomes(self, cid):
        with self.db.connect() as conn:
            return read(conn, f"reflection_marks:{cid}")

    def unfinished(self, cid):
        with self.db.connect() as conn:
            state = fact_state(conn, cid)
            return (
                bool(state and state["run_date"] and state["target_id"] > state["until_id"]),
                bool(read(conn, f"reflection_job:{cid}")),
            )

    def mode(self, cid, day, enabled):
        """A mode change applies to the next unfrozen cycle only."""
        with self.db.connect() as conn:
            if read(conn, f"life_job:{cid}"):
                return "linked"
            if not enabled:
                return "separate"
            facts = fact_state(conn, cid)
            previous = read(conn, f"reflection:{cid}")
            if read(conn, f"reflection_job:{cid}") or (
                facts and facts["run_date"] and facts["target_id"] > facts["until_id"]
            ):
                return "resume"
            if previous.get("cycle") == day or facts.get("run_date") == day:
                return (
                    "linked" if read(conn, f"life_cycle:{cid}").get("cycle") == day else "separate"
                )
            return "linked"

    def _freeze(self, conn, cid, day, now, config):
        options = config.consolidation
        previous = read(conn, f"reflection:{cid}")
        facts = fact_state(conn, cid)
        if previous.get("cycle", "") >= day or facts.get("run_date", "") >= day:
            return None
        end = conn.execute(
            "SELECT COALESCE(MAX(id),0) FROM messages WHERE conversation_id=?", (cid,)
        ).fetchone()[0]
        first = (
            not facts.get("until_id")
            and not facts.get("last_success")
            and not facts.get("next_offset")
        )
        days = options["initial_lookback_days"]
        start, ref = facts.get("until_id", 0), previous.get("until", 0)
        job = dict(
            format=1,
            visibility=revision(conn, cid),
            private_authors=restricted_authors(conn, cid),
            cid=cid,
            cycle=day,
            frozen=now,
            until=end,
            version=previous.get("version", 0),
            fact_start=start,
            fact_offset=facts.get("next_offset", 0),
            partial=0,
            fact_cutoff=now - days * 86400 if first and days else 0,
            ref_start=ref,
            cutoff=0 if previous else now - 86400,
            cursor=min(start, ref),
            offset=0,
            step=0,
            retry=0,
            draft=active(previous.get("items", []), now),
            creations=load_creations(conn, cid, now),
            aliases=[],
            cards=[],
            materials={},
        )
        if job["fact_offset"]:
            row = conn.execute(
                f"""SELECT id FROM messages WHERE conversation_id=? AND id>? AND {HUMAN_SOURCES}
                    ORDER BY id LIMIT 1""",
                (cid, start),
            ).fetchone()
            if not row:
                raise ValueError("missing partial message")
            job["partial"] = row[0]
        if not conn.execute(
            f"""SELECT 1 FROM messages WHERE conversation_id=:cid AND id<=:until
                AND (({FACT}) OR ({REFLECT})) LIMIT 1""",
            job,
        ).fetchone():
            self._publish(conn, job, now, day)
            return None
        job["interactions"] = daily_feedback(
            conn, cid, now, [config.feishu_app_id, config.feishu_tenant_key]
        )
        return job

    def begin(self, cid, day, now, can_freeze, config):
        key = f"life_job:{cid}"
        opts = config.reflection
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not active_group(conn, cid) or publication_blocked(conn, cid):
                return None
            job = read(conn, key)
            if not job:
                if not can_freeze or read(conn, f"reflection_job:{cid}"):
                    return None
                job = self._freeze(conn, cid, day, now, config)
                if not job:
                    return None
            if job["format"] != 1 or job["cid"] != cid:
                raise ValueError("invalid life checkpoint")
            # The calendar budget survives completion of a previous day's backlog.
            budget = read(conn, f"life_budget:{cid}")
            calls = budget["calls"] if budget.get("day") == day else 0
            if calls >= opts["max_calls_per_day"] or job["retry"] > now:
                # Completing older work may have used today's last call.
                if "calls" not in job:
                    write(conn, key, job)
                return None
            job.update(calls=calls + 1, retry=now + opts["retry_sec"], day=day)
            write(conn, f"life_budget:{cid}", dict(format=1, day=day, calls=calls + 1))
            write(conn, key, job)
            return job

    def batch(self, job, limit, budget):
        # Keep at most one extra row/character to detect the next segment.
        with self.db.connect() as conn:
            rows = conn.execute(
                f"""WITH pending AS (
                    SELECT m.*, ({PUBLIC}) AS allow_public, ({FACT}) AS fact, ({REFLECT}) AS reflect,
                        MAX(CASE WHEN id=:cursor+1 THEN :offset ELSE 0 END,
                            CASE WHEN id=:partial AND NOT ({REFLECT}) THEN :fact_offset ELSE 0 END
                        ) AS start_offset
                    FROM messages m WHERE conversation_id=:cid AND id>:cursor AND id<=:until
                    AND (({FACT}) OR ({REFLECT}) OR ({ASSISTANT}))
                )
                SELECT id,ts,role,sender_open_id,sender_name,source,source_message_id,
                    mentions_json, allow_public, fact, reflect, start_offset,
                    (evidence_text IS NULL OR source='imported') AS legacy,
                    substr(COALESCE(evidence_text,content),start_offset+1,:size) AS text
                FROM pending ORDER BY id LIMIT :limit""",
                dict(
                    job,
                    size=budget + 1,
                    limit=limit + 1,
                    allow_assistant=not job.get("private_authors"),
                ),
            )
            result = []
            left = budget
            for row in rows:
                if left < 0 or len(result) >= limit:
                    return result, True
                item = dict(row)
                item["parent"] = read(conn, f"parent:{job['cid']}:{row['id']}")
                item["mentions"] = json.loads(item.pop("mentions_json"))
                left -= len(item["text"])
                result.append(item)
            return result, False

    def checkpoint(self, job, done, now, day):
        cid = job["cid"]
        key = f"life_job:{cid}"
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            saved = read(conn, key)
            if (
                not active_group(conn, cid)
                or publication_blocked(conn, cid)
                or revision(conn, cid) != job.get("visibility", 0)
                or any(saved.get(k) != job[k] for k in ("cycle", "step", "calls", "day", "until"))
            ):
                raise ValueError("stale life checkpoint")
            if done:
                inserted = self._publish(conn, job, now, day)
                conn.execute("DELETE FROM sys_cache WHERE key=?", (key,))
                return inserted
            job.update(step=job["step"] + 1, retry=0)
            write(conn, key, job)
            return []

    @staticmethod
    def _publish(conn, job, now, day):
        cid, end = job["cid"], job["until"]
        facts = fact_state(conn, cid)
        if (facts.get("until_id", 0), facts.get("next_offset", 0)) != (
            job["fact_start"],
            job["fact_offset"],
        ) or read(conn, f"reflection:{cid}").get("until", 0) != job["ref_start"]:
            raise ValueError("stale life watermarks")
        inserted = IdentityRepository.write_facts(
            conn, cid, job["aliases"], job["cards"], now, frozen=job["frozen"]
        )
        conn.execute(
            """INSERT INTO consolidation_state(conversation_id,until_id,target_id,run_date,last_success)
               VALUES(?,?,?,?,?) ON CONFLICT(conversation_id) DO UPDATE SET
               until_id=excluded.until_id,next_offset=0,target_id=excluded.target_id,
               run_date=excluded.run_date,last_success=excluded.last_success,last_error='',
               calls_today=0,last_attempt=0""",
            (cid, end, end, job["cycle"], now),
        )
        ReflectionRepository.publish(conn, cid, job, now, day)
        save_creations(conn, cid, job["creations"], end, now)
        # Confirm only versions that fit a successful model request. Unseen
        # entries are read again when the next eligible human batch freezes.
        conn.executemany(
            "INSERT OR REPLACE INTO sys_cache(key,val,expires_at) VALUES(?,?,?)",
            job.get("interaction_receipts", ()),
        )
        if job.get("public", True):
            save_materials(
                conn,
                cid,
                job["cycle"],
                job["version"] + 1,
                end,
                job["materials"],
                now,
                frozen=job["frozen"],
            )
        write(conn, f"life_cycle:{cid}", dict(format=1, cycle=job["cycle"], until=end))
        return inserted
