"""Group-local works and a durable, independent ledger for use and invitations."""

from dafeiyu.domain.creations import relevant
from dafeiyu.domain.publication import publishable, withdraws
from dafeiyu.domain.reflection import active
from dafeiyu.repositories.campaign_repo import adopted_works, available_work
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
            published=marks["published"].get(i["id"]) or marks.get("used", {}).get(i["id"]),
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


def public_creations(conn, cid, now, *, scope=None):
    items = load_creations(conn, cid, now)
    items.extend(adopted_works(conn, cid, scope=scope, writing=True))
    _, recent = relevant(items, "", now)
    return [
        dict(
            id=i["id"],
            kind=i["kind"],
            title=i["title"],
            summary=i["summary"],
            expires=i["expires"],
            ts=i["ts"],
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
    # An approved card is only offered in conversation when the question
    # actually names it. No ambient suggestions, even on opening day.
    recent = [i for i in recent if not i["id"].startswith("CN")]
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


def group_context(db, cid, reflections, version, query, now, invite, config):
    """Check all new originals, including other speakers' corrections to shared work."""
    with db.connect() as conn:
        conn.execute("BEGIN")
        state = read(conn, f"reflection:{cid}")
        if state.get("version", 0) != version or not active_group(conn, cid):
            return [], None
        creations = read(conn, f"creations:{cid}") if config.daily_life_enabled else {}
        marks = _ledger(conn, cid)
        items = _available(creations, marks, now)
        if config.feishu_campaigns_enabled and query and not withdraws(query, "creation"):
            items.extend(
                adopted_works(conn, cid, scope=[config.feishu_app_id, config.feishu_tenant_key])
            )
        extras = list(_hints(items, query, now, invite))
        # Card adoption and withdrawal are checked against the persisted entry,
        # not the cursor for model-proposed creations or private reflections.
        if not config.daily_life_enabled:
            return extras, {}
        checks = read(conn, f"reflection_checks:{cid}")
        cursors = [
            max(state["until"], checks.get(i["id"], 0)) for i in reflections if not i["subject"]
        ]
        cursors.extend(
            max(creations["until"], marks["checked"].get(i["id"], 0))
            for i in extras
            if not i["id"].startswith("CN")
        )
        if not cursors:
            return extras, {}
        rows = conn.execute(
            f"""SELECT id,substr(evidence_text,1,1201) FROM messages
            WHERE conversation_id=? AND id>? AND {HUMAN} ORDER BY id LIMIT 21""",
            (cid, min(cursors)),
        ).fetchall()
        if len(rows) > 20 or sum(len(r[1]) for r in rows) > 1200:
            return [item for item in extras if item["id"].startswith("CN")], None
        return extras, {str(r[0]): r[1] for r in rows}


def review_creations(conn, cid, hints):
    hints.used = [
        i for i in hints.used if not i["id"].startswith("CN") or available_work(conn, cid, i["id"])
    ]
    candidates = [
        i for i in hints.items.values() if "creation" in i and not i["id"].startswith("CN")
    ]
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


def record_creations(db, cid, ids, reason, now, version, *, scope=None):
    """Reserve before the network call. Only a definite rejection releases an invitation."""
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        card_ids = {key for key in ids if key.startswith("CN")}
        if card_ids and reason == "uncertain":
            approved = {i["id"] for i in adopted_works(conn, cid, scope=scope)}
            if not card_ids <= approved:
                raise ValueError("adopted name unavailable")
        # The reply's published_refs retain each card source. Chat cannot write
        # back into the campaign or alter the approval's visibility/version.
        ids = [key for key in ids if key not in card_ids]
        if not ids:
            return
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
                    # A direct mention is a use, never a replacement for a
                    # previous public diary/dream receipt.
                    marks.setdefault("used", {})[item["id"]] = dict(
                        sent=reason["sent"], revision=item["revision"], at=now
                    )
        write(conn, f"creation_marks:{cid}", marks)
