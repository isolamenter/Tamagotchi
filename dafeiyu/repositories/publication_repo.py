"""Schema-3 handoff from an atomic daily snapshot to independent public writing."""

import json
import re
from datetime import date, timedelta

from dafeiyu.domain.publication import publishable, restricted, restriction_target, withdraws
from dafeiyu.repositories.campaign_repo import adopted_works
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.creation_repo import load_creations, mark_published, public_creations
from dafeiyu.repositories.reflection_repo import HUMAN, read, write
from dafeiyu.repositories.visibility import (
    CONTEXT,
    PUBLIC,
    attribution_names,
    publication_blocked,
    revision,
)


class Restrictions:
    """Resolve one group's text requests against individual sources, never a whole day."""

    def __init__(self, conn, cid, kind, rows, now):
        self.refs = set()
        self.people = set()
        self.topics = set()
        self.corrections = {}
        for row in rows:
            text = row["text"]
            if not withdraws(text, kind):
                continue
            parent = read(conn, f"parent:{cid}:{row['id']}").get("id")
            scope, terms = restriction_target(text)
            if parent and (scope != "correction" or not terms):
                # A quoted source has priority over guesses from surrounding messages.
                self.refs.add(parent)
                self.refs.update(read(conn, f"published_refs:{cid}:{parent}"))
                continue
            if scope == "speaker":
                self.people.add(row["sender_open_id"])
            elif scope == "topic":
                self.topics.update(terms)
            elif scope == "correction":
                # An ordinary cancellation is scoped to the speaker AND the named matter.
                if terms:
                    self.corrections.setdefault(row["sender_open_id"], set()).update(terms)
            else:
                # "这件事别写进日记" refers to the speaker's preceding contribution.
                prior = conn.execute(
                    f"""SELECT id,substr(evidence_text,1,12001) AS text FROM messages
                    WHERE conversation_id=? AND id<? AND sender_open_id=? AND ts>=? AND {HUMAN}
                    ORDER BY id DESC LIMIT 8""",
                    (cid, row["id"], row["sender_open_id"], row["ts"] - 86400),
                )
                for source in prior:
                    if not any(withdraws(source["text"], k) for k in ("diary", "dream")):
                        self.refs.add(source["id"])
                        break

        if self.refs or self.topics or self.people or self.corrections:
            for work in load_creations(conn, cid, now):
                proof = [
                    {"sender_open_id": e["sender"], "text": e["quote"]} for e in work["evidence"]
                ]
                if self.affects(_work_item(work), proof):
                    self.refs.add(work["id"])

    def affects_history(self, conn, cid, item):
        originals = ()
        if self.people or self.corrections:
            originals = _human_sources(conn, cid, item.get("refs", ()))
        return self.affects(item, originals)

    def affects(self, item, sources=()):
        if self.refs.intersection(item.get("refs", ())) or item.get("creation") in self.refs:
            return True
        for row in sources:
            sender = row["sender_open_id"]
            if sender in self.people or any(
                term in row["text"].casefold() for term in self.corrections.get(sender, ())
            ):
                return True
        if not self.topics:
            return False
        words = [
            item.get(k, "")
            for k in ("title", "summary", "theme", "public_detail", "angle", "feeling")
        ]
        words.extend(item.get("motifs", ()))
        words.extend(item.get("aliases", ()))
        words.extend(row["text"] for row in sources)
        return any(term in word.casefold() for word in words for term in self.topics)


def _human_sources(conn, cid, ids):
    if not ids:
        return []
    return conn.execute(
        f"""SELECT id,ts,sender_open_id,evidence_text AS text FROM messages
        WHERE conversation_id=? AND id IN (SELECT value FROM json_each(?)) AND {HUMAN}""",
        (cid, json.dumps(list(ids))),
    ).fetchall()


def _excluded(snapshot, kind):
    # A pre-upgrade pause marked every work. Recheck its original request
    # instead of carrying a blanket exclusion into future snapshots.
    if kind in snapshot.get("pauses", {}):
        return {}
    return snapshot.get("excluded", {}).get(kind, {})


def _work_item(work):
    refs = [e["id"] for e in work["evidence"]]
    if sent := (work.get("published") or {}).get("sent"):
        refs.append(sent)
    return dict(work, refs=refs, creation=work["id"])


def _dream_item(conn, cid, row):
    return dict(
        theme=row["content"], refs=[row["id"], *read(conn, f"published_refs:{cid}:{row['id']}")]
    )


def save_materials(conn, cid, day, version, until, materials, now, *, frozen=None):
    """Caller owns the transaction for all three products of a daily review."""
    key = f"public_materials:{cid}"
    old = read(conn, key)
    if old.get("date", "") >= day:
        raise ValueError("duplicate public snapshot")
    notices = _human_sources(
        conn, cid, set(materials.get("notice_ids", ())) | set(old.get("pauses", {}).values())
    )
    works = load_creations(conn, cid, now)
    # A named or quoted restriction before the freeze applies equally to an
    # approved card work. Never treat a later approval as part of this cycle.
    works.extend(
        work
        for work in adopted_works(conn, cid, writing=True)
        if work["ts"] <= (now if frozen is None else frozen)
    )
    excluded = {}
    filtered = {}
    for kind in ("diary", "dream"):
        limits = Restrictions(conn, cid, kind, notices, now)
        field = kind + "_candidates"
        filtered[field] = [
            item
            for item in materials.get(field, ())
            if _sources_safe(conn, cid, kind, item, limits)
        ]
        excluded[kind] = {
            work["id"]: work["revision"]
            for work in works
            if _excluded(old, kind).get(work["id"]) == work["revision"]
            or work["id"] in limits.refs
            or limits.affects(_work_item(work))
        }
        if kind == "diary":
            recent = [
                item
                for item in old.get("recent", ())
                if item["creation"] not in excluded[kind]
                and not limits.affects_history(conn, cid, item)
            ]
        else:
            # Only remember revoked dreams that could still enter the recent window.
            dreams = conn.execute(
                """SELECT id, content FROM messages WHERE conversation_id=? AND role='assistant'
                AND source='dream' AND source_message_id!='' ORDER BY id DESC LIMIT 12""",
                (cid,),
            )
            excluded_dreams = [
                r["id"]
                for r in dreams
                if r["id"] in old.get("excluded_dreams", ())
                or limits.affects_history(conn, cid, _dream_item(conn, cid, r))
            ]
    write(
        conn,
        key,
        {
            "schema": 2,
            "date": day,
            "version": version,
            "until": until,
            "created": now,
            "frozen": now if frozen is None else frozen,
            **filtered,
            "excluded": excluded,
            "excluded_dreams": excluded_dreams,
            "recent": recent,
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
            ORDER BY id""",
        (cid, until, since),
    )
    # A busy group can have hundreds of unrelated messages overnight. Scan
    # locally, retaining only actual notices and the latest potential motifs.
    notices, night = [], []
    for row in rows:
        text = row["text"]
        if len(text) > 12000:
            return None  # The unexamined suffix can contain a withdrawal.
        if withdraws(text, "diary") or withdraws(text, "dream"):
            notices.append(row)
        elif _NIGHT.search(text):
            night.append(row)
    return notices + night[-120:]


def _sources_safe(conn, cid, kind, item, limits):
    refs = item["refs"]
    if not refs:
        return bool(item.get("creation")) and not limits.affects(item)
    rows = conn.execute(
        f"""SELECT id,sender_open_id,sender_name,
            substr(CASE WHEN role='user' THEN evidence_text ELSE content END,1,12001) AS text
            FROM messages WHERE conversation_id=? AND id IN ({",".join("?" for _ in refs)})
            AND {CONTEXT} AND {PUBLIC} AND (({HUMAN}) OR (role='assistant' AND source IN ('direct','proactive')))""",
        (cid, *refs),
    ).fetchall()
    return (
        len(rows) == len(refs)
        and not limits.affects(item, rows)
        and all(
            len(row["text"]) <= 12000
            and not restricted(row["text"], kind)
            and not (len(row["sender_name"]) > 1 and row["sender_name"] in str(item))
            for row in rows
        )
    )


class PublicationRepository:
    def __init__(self, db, state):
        self.db, self.state = db, state
        self.scope = [state.config.feishu_app_id, state.config.feishu_tenant_key]

    def _context(self, conn, cid, kind, day, now, snapshot):
        yesterday = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        cycle = day if kind == "diary" else yesterday
        current = snapshot.get("date") == cycle
        until = snapshot.get("until", 0) if current else 0
        # With no completed review only a small, independently filtered morning
        # supplement is possible. Never touch the formal processing cursor.
        since = 0 if current else now - 15 * 3600
        updates = _updates(conn, cid, until, since)
        guard = {
            "schema": 1,
            "visibility": revision(conn, cid),
            "cid": cid,
            "date": day,
            "kind": kind,
            "version": snapshot.get("version"),
            "cycle": snapshot.get("date"),
            "until": until,
            "since": since,
            "offered": {},
            "used": None,
            "recent": False,
        }
        payload = {"materials": [], "recent": []}
        if kind == "dream":
            payload["diary_delivered"] = False
        if updates is None:
            return payload, guard
        notices = _human_sources(conn, cid, snapshot.get("pauses", {}).values())
        limits = Restrictions(conn, cid, kind, [*notices, *updates], now)

        protected = attribution_names(conn, cid)

        def offer(detail, refs, creation="", human_refs=()):
            if any(name in str(detail) for name in protected):
                return
            index = kind[0].upper() + str(len(payload["materials"]) + 1)
            item = dict(refs=refs, creation=creation, human_refs=human_refs, **detail)
            if publishable(str(detail), kind) and _sources_safe(conn, cid, kind, item, limits):
                payload["materials"].append(dict(id=index, **detail))
                guard["offered"][index] = item
                return True

        works = (
            [
                item
                for item in public_creations(conn, cid, now, scope=self.scope)
                if not item["id"].startswith("CN")
                or item["ts"] <= snapshot.get("frozen", snapshot["created"])
            ]
            if current
            else []
        )
        if current:
            for candidate in snapshot[kind + "_candidates"]:
                detail = {k: v for k, v in candidate.items() if k not in {"refs", "human_refs"}}
                detail["kind"] = "shared_moment" if kind == "diary" else "association"
                offer(detail, candidate["refs"], human_refs=candidate.get("human_refs", ()))
            used = {row["creation"] for row in snapshot["recent"]}
            excluded = _excluded(snapshot, kind)
            offered_works = 0
            for item in works:
                if item["id"] in excluded or (kind == "diary" and item["id"] in used):
                    continue
                if offer(
                    {k: item[k] for k in ("kind", "title", "summary")}, item["refs"], item["id"]
                ):
                    offered_works += 1
                    if offered_works == 3:
                        break
        if kind == "diary":
            live = {work["id"] for work in works}
            payload["recent"] = [
                row["theme"]
                for row in snapshot["recent"]
                if not limits.affects_history(conn, cid, row)
                and (not row["creation"] or row["creation"] in live)
                and not any(name in row["theme"] for name in protected)
                and all(
                    conn.execute(
                        f"SELECT 1 FROM messages WHERE conversation_id=? AND id=? AND {CONTEXT} AND {PUBLIC}",
                        (cid, ref),
                    ).fetchone()
                    for ref in row.get("refs", ())
                )
            ]
        else:
            for row in reversed(updates):
                if row["ts"] < now - 15 * 3600 or restricted(row["text"], kind):
                    continue
                motifs = list(dict.fromkeys(_NIGHT.findall(row["text"])))[:2]
                if motifs and offer(dict(kind="night", motifs=motifs), [row["id"]]):
                    break
            published = conn.execute(
                f"""SELECT id,source,ts,content FROM messages WHERE conversation_id=? AND {CONTEXT}
                    AND role='assistant' AND source IN ('dream','diary') AND source_message_id!=''
                    AND NOT EXISTS(SELECT 1 FROM sys_cache
                        WHERE key='publication_status:' || conversation_id || ':' || source_message_id
                        AND val!='sent')
                    ORDER BY id DESC LIMIT 12""",
                (cid,),
            )
            for row in published:
                if row["source"] == "diary":
                    if self.state.local_date_hour(row["ts"])[0] == yesterday:
                        payload["diary_delivered"] = True
                elif (
                    len(payload["recent"]) < 2
                    and publishable(row["content"], kind)
                    and not any(name in row["content"] for name in protected)
                    and row["id"] not in snapshot.get("excluded_dreams", ())
                    and not limits.affects_history(conn, cid, _dream_item(conn, cid, row))
                ):
                    payload["recent"].append(row["content"][:120])
                    guard.setdefault("recent_dream_ids", []).append(row["id"])
        guard["recent"] = bool(payload["recent"])
        return payload, guard

    def begin(self, cid, kind, day, now):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not active_group(conn, cid) or publication_blocked(conn, cid):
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

    def _valid(self, conn, cid, guard, now):
        if (
            guard["cid"] != cid
            or not active_group(conn, cid)
            or publication_blocked(conn, cid)
            or revision(conn, cid) != guard.get("visibility", 0)
        ):
            return False
        snapshot = read(conn, f"public_materials:{cid}")
        if (guard["cycle"], guard["version"]) != (snapshot.get("date"), snapshot.get("version")):
            return False
        if not guard["offered"] and not guard["recent"]:
            return True
        updates = _updates(conn, cid, guard["until"], guard["since"])
        if updates is None:
            return False
        notices = _human_sources(conn, cid, snapshot.get("pauses", {}).values())
        limits = Restrictions(conn, cid, guard["kind"], [*notices, *updates], now)
        if guard["kind"] == "dream" and guard["recent"]:
            # A sequel may rely on recent dreams even when it uses no numbered
            # material. Never infer those sources from today's latest two rows.
            if not guard.get("recent_dream_ids"):
                return False
            for mid in guard["recent_dream_ids"]:
                row = conn.execute(
                    f"""SELECT id,content FROM messages WHERE conversation_id=? AND id=?
                        AND role='assistant' AND source='dream' AND {CONTEXT}""",
                    (cid, mid),
                ).fetchone()
                if not row or limits.affects_history(conn, cid, _dream_item(conn, cid, row)):
                    return False
        # Before writing, all offered details will reach Chat. Afterwards only
        # the materials used by the article can invalidate its delivery.
        offered = guard["offered"]
        selected = offered if guard["used"] is None else guard["used"]
        if not all(key in offered for key in selected):
            return False
        offered = [offered[key] for key in selected]
        if any(not _sources_safe(conn, cid, guard["kind"], item, limits) for item in offered):
            return False
        if any(item["creation"] for item in offered):
            valid = {item["id"] for item in public_creations(conn, cid, now, scope=self.scope)}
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
                not active_group(conn, cid)
                or publication_blocked(conn, cid)
                or revision(conn, cid) != guard.get("visibility", 0)
                or snapshot.get("date") != guard["date"]
                or snapshot["status"] != "pending"
                or snapshot["calls"] != guard["attempt"]
            ):
                return False
            guard["used"] = article.used
            safe = bool(article.text) and self._valid(conn, cid, guard, now)
            if safe:
                chosen = guard["offered"][article.used[0]]
                snapshot["recent"] = [
                    *snapshot["recent"],
                    {
                        "creation": chosen["creation"],
                        "theme": chosen.get("public_detail") or chosen["title"],
                        "refs": chosen["refs"],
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
        chosen = [guard["offered"][idx] for idx in guard["used"]]
        ids = [item["creation"] for item in chosen if item["creation"]]
        refs = sorted({ref for item in chosen for ref in item["refs"]})
        if not ids and not refs:
            return
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT id FROM messages WHERE conversation_id=? AND source=?
                AND role='assistant' AND source_message_id!='' AND content=?
                ORDER BY id DESC LIMIT 1""",
                (cid, guard["kind"], job["text"]),
            ).fetchone()
            if row:
                key = f"published_refs:{cid}:{row['id']}"
                sources = list(dict.fromkeys([*read(conn, key), *refs, *ids]))
                write(conn, key, sources)
                mark_published(conn, cid, ids, row["id"], now)
