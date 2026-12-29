"""Group-local works and a durable, independent ledger for use and invitations."""

from dafeiyu.domain.creations import relevant
from dafeiyu.domain.publication import publishable
from dafeiyu.domain.reflection import active
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.reflection_repo import HUMAN, read, write


def _ledger(conn, cid):
    return read(conn, f"creation_marks:{cid}") or dict(
        schema=1, checked={}, withdrawn={}, invitations={}, published={}
    )


def _available(state, marks, now):
    return [
        dict(
            i,
            outcome=marks["invitations"].get(i["invite_id"]),
            published=marks["published"].get(i["id"]),
        )
        for i in active(state.get("items", []), now)
        if i["id"] not in marks["withdrawn"]
    ]


def load_creations(conn, cid, now):
    return _available(read(conn, f"creations:{cid}"), _ledger(conn, cid), now)


def save_creations(conn, cid, items, until, now):
    # Never copy an old outcome or a withdrawn work from a frozen draft.
    items = _available({"items": items}, _ledger(conn, cid), now)
    for item in items:
        item.pop("outcome")
        item.pop("published")
    write(conn, f"creations:{cid}", dict(schema=1, until=until, items=items))


def public_creations(conn, cid, now):
    _, recent = relevant(load_creations(conn, cid, now), "", now)
    return [
        dict(
            id=i["id"],
            kind=i["kind"],
            title=i["title"],
            summary=i["summary"],
            expires=i["expires"],
            refs=[e["id"] for e in i["evidence"]],
        )
        for i in recent
        if publishable(i["title"] + i["summary"], "creation")
    ][:6]


def mark_published(conn, cid, ids, message_id, now):
    if not ids:
        return
    marks = _ledger(conn, cid)
    for item in load_creations(conn, cid, now):
        if item["id"] in ids:
            marks["published"][item["id"]] = dict(
                sent=message_id, revision=item["revision"], at=now
            )
    write(conn, f"creation_marks:{cid}", marks)


def _hints(items, query, now, invite):
    named, recent = relevant(items, query, now)
    if invite:
        wish = next(
            (i for i in recent if i["invitation"] and not i["outcome"]),
            None,
        )
        if wish:
            yield dict(
                id=wish["invite_id"],
                creation=wish["id"],
                subject="",
                kind="invite",
                cue=wish["title"],
                effect=wish["invitation"],
                stop="只许在轻松的群聊空隙独立邀请一次",
                start=0,
                expires=wish["expires"],
            )
    for i in (named + recent)[:4]:
        # Two works can have a common alias. Suppress the lore until disambiguated.
        ambiguous = i in named and len(named) > 1
        shared = i["kind"] == "work"
        yield dict(
            id=i["id"],
            creation=i["id"],
            names=[i["title"], *i["aliases"]],
            subject="",
            kind=i["kind"],
            cue=i["title"],
            effect=(
                "遇到同名作品，先澄清所指，不补充设定"
                if ambiguous
                else ("本群共同虚构的设定：" if shared else "只是我自己的想法：") + i["summary"]
            ),
            stop="不邀约，不当现实，不假定对方参与过，不主动续写",
            start=0,
            expires=i["expires"],
        )


def group_context(db, cid, reflections, version, query, now, invite):
    """Check all new originals, including other speakers' corrections to shared work."""
    with db.connect() as conn:
        conn.execute("BEGIN")
        state = read(conn, f"reflection:{cid}")
        if state.get("version", 0) != version or not active_group(conn, cid):
            return [], None
        creations = read(conn, f"creations:{cid}")
        marks = _ledger(conn, cid)
        extras = list(_hints(_available(creations, marks, now), query, now, invite))
        checks = read(conn, f"reflection_checks:{cid}")
        cursors = [
            max(state["until"], checks.get(i["id"], 0)) for i in reflections if not i["subject"]
        ]
        cursors.extend(max(creations["until"], marks["checked"].get(i["id"], 0)) for i in extras)
        if not cursors:
            return [], {}
        rows = conn.execute(
            f"""SELECT id,substr(evidence_text,1,1201) FROM messages
            WHERE conversation_id=? AND id>? AND {HUMAN} ORDER BY id LIMIT 21""",
            (cid, min(cursors)),
        ).fetchall()
        if len(rows) > 20 or sum(len(r[1]) for r in rows) > 1200:
            return [], None
        return extras, {str(r[0]): r[1] for r in rows}


def review_creations(conn, cid, hints):
    candidates = [i for i in hints.items.values() if "creation" in i]
    if not candidates:
        return
    marks = _ledger(conn, cid)
    rows = hints.updates.get("", {})
    for item in candidates:
        key = item["id"]
        mid = hints.dismissed.get(key) or next(
            (
                mid
                for mid, text in rows.items()
                if any(
                    text.strip().startswith(stop + name)
                    for name in item.get("names", ())
                    for stop in ("别再提", "不要再提", "别再聊", "不要再聊")
                )
            ),
            None,
        )
        if mid:
            dismissal = {"withdrawn": mid}
            if item["kind"] == "invite":
                marks["invitations"].setdefault(key, dismissal)
            else:
                marks["withdrawn"][key] = dismissal
        if rows:
            marks["checked"][key] = max(marks["checked"].get(key, 0), max(map(int, rows)))
    # A contradictory selection must not roll back an explicit withdrawal.
    hints.used = [
        i
        for i in hints.used
        if i.get("creation") not in marks["withdrawn"] and i["id"] not in marks["invitations"]
    ]
    write(conn, f"creation_marks:{cid}", marks)


def record_creations(db, cid, ids, reason, now, version):
    """Reserve before the network call. Only a definite rejection releases an invitation."""
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        marks = _ledger(conn, cid)
        state = read(conn, f"creations:{cid}")
        items = _available(state, marks, now)
        for key in ids:
            invite = key.startswith("I")
            item = next(
                (
                    i
                    for i in items
                    if i["invite_id" if invite else "id"] == key
                    and (not invite or i["kind"] == "wish")
                ),
                None,
            )
            if reason == "uncertain":
                if not item or not active_group(conn, cid):
                    raise ValueError("unavailable creation")
                if version != read(conn, f"reflection:{cid}").get("version", 0):
                    raise ValueError("creation version changed")
                since = max(state["until"], marks["checked"].get(key, 0))
                if conn.execute(
                    f"SELECT 1 FROM messages WHERE conversation_id=? AND id>? AND {HUMAN} LIMIT 1",
                    (cid, since),
                ).fetchone():
                    raise ValueError("unchecked creation updates")
                if invite:
                    if not item["invitation"] or item["outcome"]:
                        raise ValueError("invitation unavailable")
                    marks["invitations"][key] = "uncertain"
            elif reason == "rejected":
                if marks["invitations"].get(key) == "uncertain":
                    del marks["invitations"][key]
            elif isinstance(reason, dict) and "sent" in reason:
                if invite:
                    marks["invitations"][key] = reason
                if item:
                    marks["published"][item["id"]] = dict(
                        sent=reason["sent"], revision=item["revision"], at=now
                    )
        write(conn, f"creation_marks:{cid}", marks)
