"""Schema-3 handoff from an atomic daily snapshot to independent public writing."""

import re
from datetime import date, timedelta

from dafeiyu.domain.publication import publishable, restricted, trip_only, withdraws
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.creation_repo import load_creations, mark_published, public_creations
from dafeiyu.repositories.reflection_repo import HUMAN, read, write


def save_materials(conn, cid, day, version, until, materials, now):
    """Caller owns the transaction for all three products of a daily review."""
    key = f"public_materials:{cid}"
    old = read(conn, key)
    if old.get("date", "") >= day:
        raise ValueError("duplicate public snapshot")
    pauses = materials.get("pauses", {})
    # A publication restriction does not rewrite facts or delete a work.
    # Suppress the existing versions until independently revised or retired.
    # Replacing the snapshot or rotating the top three works cannot clear it.
    active = {item["id"]: item["revision"] for item in load_creations(conn, cid, now)}
    excluded = {
        kind: {
            key: revision
            for key, revision in active.items()
            if kind in pauses or old.get("excluded", {}).get(kind, {}).get(key) == revision
        }
        for kind in ("diary", "dream")
    }
    write(
        conn,
        key,
        {
            "schema": 1,
            "date": day,
            "version": version,
            "until": until,
            "created": now,
            "diary_candidates": materials.get("diary_candidates", []),
            "dream_candidates": materials.get("dream_candidates", []),
            "pauses": pauses,
            "excluded": excluded,
            "dream_floor": max(pauses.get("dream", 0), old.get("dream_floor", 0)),
            "recent": [] if "diary" in pauses else old.get("recent", []),
            "status": "pending",
            "calls": 0,
            "retry": 0,
        },
    )


# Only public, non-personal nouns cross the overnight boundary, never a snippet
# of the actual message, even for a GM-triggered dream.
_NIGHT = re.compile(
    r"月亮|月光|晚霞|朝霞|日出|星空|流星|彩虹|雪花|云朵|海浪|水母|萤火虫|棉花糖|冰淇淋"
)


def _updates(conn, cid, until, since=0):
    rows = conn.execute(
        f"""SELECT id, ts, sender_open_id, substr(evidence_text,1,12001) AS text
            FROM messages WHERE conversation_id=? AND id>? AND ts>=? AND {HUMAN}
            ORDER BY id LIMIT 121""",
        (cid, until, since),
    ).fetchall()
    if len(rows) > 120 or sum(len(r["text"]) for r in rows) > 12000:
        return None
    return rows


def _blocked(updates, kind):
    """Ambiguous restrictions pause public use. Never infer a permanent preference."""
    if updates is None:
        return True
    return any(withdraws(r["text"], kind) and not trip_only(r["text"]) for r in updates)


def _sources_safe(conn, cid, kind, item, updates):
    refs = item["refs"]
    if not refs:
        return bool(item.get("creation"))
    rows = conn.execute(
        f"""SELECT id,sender_open_id,sender_name,
            substr(CASE WHEN role='user' THEN evidence_text ELSE content END,1,12001) AS text
            FROM messages WHERE conversation_id=? AND id IN ({",".join("?" for _ in refs)})
            AND (({HUMAN}) OR (role='assistant' AND source IN ('direct','proactive')))""",
        (cid, *refs),
    ).fetchall()
    # An explicit cancellation of someone's trip still allows unrelated
    # contributions by other participants to an already separate joke.
    paused = {r["sender_open_id"] for r in updates if withdraws(r["text"], kind)}
    return len(rows) == len(refs) and all(
        len(row["text"]) <= 12000
        and not restricted(row["text"], kind)
        and row["sender_open_id"] not in paused
        and not (len(row["sender_name"]) > 1 and row["sender_name"] in str(item))
        for row in rows
    )


class PublicationRepository:
    def __init__(self, db, state):
        self.db, self.state = db, state

    def _context(self, conn, cid, kind, day, now, snapshot):
        yesterday = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        cycle = day if kind == "diary" else yesterday
        current = snapshot.get("date") == cycle
        until = snapshot.get("until", 0) if current else 0
        # With no completed review only a small, independently filtered morning
        # supplement is possible. Never touch the formal processing cursor.
        since = 0 if current else now - 15 * 3600
        updates = _updates(conn, cid, until, since)
        blocked = _blocked(updates, kind)
        guard = {
            "schema": 1,
            "cid": cid,
            "date": day,
            "kind": kind,
            "version": snapshot.get("version"),
            "cycle": snapshot.get("date"),
            "until": until,
            "since": since,
            "offered": {},
            "used": [],
            "recent": False,
        }
        payload = {"materials": [], "recent": []}
        if kind == "dream":
            payload["diary_delivered"] = False
        if blocked or (current and kind in snapshot.get("pauses", {})):
            return payload, guard

        def offer(detail, refs, creation="", human_refs=()):
            index = kind[0].upper() + str(len(payload["materials"]) + 1)
            item = dict(refs=refs, creation=creation, human_refs=human_refs, **detail)
            if publishable(str(detail), kind) and _sources_safe(conn, cid, kind, item, updates):
                payload["materials"].append(dict(id=index, **detail))
                guard["offered"][index] = item

        if current:
            for candidate in snapshot[kind + "_candidates"]:
                detail = {k: v for k, v in candidate.items() if k not in {"refs", "human_refs"}}
                detail["kind"] = "shared_moment" if kind == "diary" else "association"
                offer(detail, candidate["refs"], human_refs=candidate.get("human_refs", ()))
            used = {row["creation"] for row in snapshot["recent"]}
            excluded = snapshot["excluded"][kind]
            for item in public_creations(conn, cid, now)[:3]:
                if item["id"] in excluded or (kind == "diary" and item["id"] in used):
                    continue
                offer({k: item[k] for k in ("kind", "title", "summary")}, item["refs"], item["id"])
        if kind == "diary":
            payload["recent"] = [row["theme"] for row in snapshot["recent"]]
        else:
            for row in reversed(updates):
                if row["ts"] < now - 15 * 3600 or restricted(row["text"], kind):
                    continue
                motifs = list(dict.fromkeys(_NIGHT.findall(row["text"])))[:2]
                if motifs:
                    offer(dict(kind="night", motifs=motifs), [row["id"]])
                    break
            published = conn.execute(
                """SELECT source,ts,content FROM messages WHERE conversation_id=? AND id>?
                    AND role='assistant' AND source IN ('dream','diary') AND source_message_id!=''
                    ORDER BY id DESC LIMIT 12""",
                (cid, snapshot.get("dream_floor", 0)),
            )
            for row in published:
                if row["source"] == "diary":
                    if self.state.local_date_hour(row["ts"])[0] == yesterday:
                        payload["diary_delivered"] = True
                elif len(payload["recent"]) < 2 and publishable(row["content"], kind):
                    payload["recent"].append(row["content"][:120])
        guard["recent"] = bool(payload["recent"])
        return payload, guard

    def begin(self, cid, kind, day, now):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not active_group(conn, cid):
                return None
            key = f"public_materials:{cid}"
            snapshot = read(conn, key)
            if kind == "diary" and (
                snapshot.get("date") != day
                or snapshot["status"] != "pending"
                or read(conn, f"daily_diary:{cid}").get("date") == day
                or snapshot["calls"] >= 3
                or snapshot["retry"] > now
            ):
                return None
            payload, guard = self._context(conn, cid, kind, day, now, snapshot)
            if kind == "diary":
                if not payload["materials"]:
                    snapshot["status"] = "skipped"
                    write(conn, key, snapshot)
                    return None
                snapshot.update(calls=snapshot["calls"] + 1, retry=now + 60)
                guard["attempt"] = snapshot["calls"]
                write(conn, key, snapshot)
            return payload, guard

    @staticmethod
    def _valid(conn, cid, guard, now):
        if guard["cid"] != cid or not active_group(conn, cid):
            return False
        snapshot = read(conn, f"public_materials:{cid}")
        if (guard["cycle"], guard["version"]) != (snapshot.get("date"), snapshot.get("version")):
            return False
        if not guard["offered"] and not guard["recent"]:
            return True
        updates = _updates(conn, cid, guard["until"], guard["since"])
        if _blocked(updates, guard["kind"]):
            return False
        offered = guard["offered"].values()
        if any(withdraws(r["text"], guard["kind"]) for r in updates) and any(
            not _sources_safe(conn, cid, guard["kind"], item, updates) for item in offered
        ):
            return False
        if any(item["creation"] for item in offered):
            valid = {item["id"] for item in public_creations(conn, cid, now)}
            if any(item["creation"] and item["creation"] not in valid for item in offered):
                return False
        return True

    def valid(self, cid, guard, now):
        with self.db.connect() as conn:
            conn.execute("BEGIN")
            return self._valid(conn, cid, guard, now)

    def revoke_diary(self, cid, guard):
        """Retire this draft, without touching messages, a newer draft or an independent one."""
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            key = f"daily_diary:{cid}"
            draft = read(conn, key)
            if draft.get("publication") == guard:
                write(
                    conn, key, {"date": guard["date"], "ready": False, "text": "", "evidence": []}
                )
                snapshot = read(conn, f"public_materials:{cid}")
                if snapshot.get("version") == guard["version"]:
                    snapshot.update(status="skipped", recent=snapshot["recent"][:-1])
                    write(conn, f"public_materials:{cid}", snapshot)

    def finish_diary(self, cid, guard, article, now):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            key = f"public_materials:{cid}"
            snapshot = read(conn, key)
            if (
                snapshot.get("date") != guard["date"]
                or snapshot["status"] != "pending"
                or snapshot["calls"] != guard["attempt"]
            ):
                return False
            safe = bool(article.text) and self._valid(conn, cid, guard, now)
            if safe:
                guard["used"] = article.used
                chosen = guard["offered"][article.used[0]]
                snapshot["recent"] = [
                    *snapshot["recent"],
                    {
                        "creation": chosen["creation"],
                        "theme": chosen.get("public_detail") or chosen["title"],
                    },
                ][-5:]
                write(
                    conn,
                    f"daily_diary:{cid}",
                    {
                        "date": guard["date"],
                        "text": article.text,
                        "ready": True,
                        "evidence": [{"message_id": mid} for mid in chosen["human_refs"]],
                        "publication": guard,
                    },
                )
            snapshot["status"] = "written" if safe else "skipped"
            write(conn, key, snapshot)
            return safe

    def published(self, cid, job, now):
        guard = job["publication"]
        ids = [guard["offered"][idx]["creation"] for idx in guard["used"]]
        ids = [i for i in ids if i]
        if ids:
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    """SELECT id FROM messages WHERE conversation_id=? AND source=?
                    AND role='assistant' AND source_message_id!='' AND content=?
                    ORDER BY id DESC LIMIT 1""",
                    (cid, guard["kind"], job["text"]),
                ).fetchone()
                if row:
                    mark_published(conn, cid, ids, row["id"], now)
