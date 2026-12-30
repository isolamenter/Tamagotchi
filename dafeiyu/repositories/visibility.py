"""Revocations are durable overlays. Never rewrite the source or its evidence."""

import json
import time

# Message, alias and memory IDs are database-wide primary keys.
VISIBLE = "NOT EXISTS(SELECT 1 FROM sys_cache WHERE key='hidden:' || id)"
CONTEXT = VISIBLE + " AND NOT EXISTS(SELECT 1 FROM sys_cache WHERE key='transient:' || id)"
ORIGINAL = (
    CONTEXT
    + " AND NOT EXISTS(SELECT 1 FROM sys_cache WHERE key='member_action:' || conversation_id || ':' || source_message_id)"
)
MEMORY_VISIBLE = "NOT EXISTS(SELECT 1 FROM sys_cache WHERE key='paused:' || id)"
ALIAS_VISIBLE = "NOT EXISTS(SELECT 1 FROM sys_cache WHERE key='retired:' || id)"
PUBLIC = """NOT EXISTS(SELECT 1 FROM sys_cache WHERE key='member:' || conversation_id || ':' || sender_open_id
    AND json_extract(val,'$.no_public')=1)"""


def value(conn, key, default=None):
    row = conn.execute("SELECT val FROM sys_cache WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def put(conn, key, data):
    conn.execute(
        "INSERT OR REPLACE INTO sys_cache(key,val) VALUES(?,?)",
        (key, json.dumps(data, ensure_ascii=False, separators=(",", ":"))),
    )


def publication_blocked(conn, cid):
    """A durable inbox entry stays unreviewed if applying its controls rolls back."""
    return bool(
        conn.execute(
            """SELECT 1 FROM sys_cache i JOIN conversations c ON c.id=?
           WHERE i.key GLOB 'inbox:*' AND json_extract(i.val,'$.message.chat_id')=c.chat_id
           AND json_extract(i.val,'$.message.message_type') IN ('text','post')
           AND json_extract(i.val,'$.reviewed') IS NOT 1 LIMIT 1""",
            (cid,),
        ).fetchone()
    )


def revision(conn, cid):
    return int(value(conn, f"visibility:{cid}", 0))


def visible(conn, cid, mid):
    return bool(
        conn.execute(
            f"SELECT 1 FROM messages WHERE conversation_id=? AND id=? AND {VISIBLE}", (cid, mid)
        ).fetchone()
    )


def recalled(conn, chat_id, platform_id):
    if not platform_id:
        return False
    tenant = value(conn, f"tenant:{chat_id}", "")
    return bool(
        value(conn, f"recall:{chat_id}:{platform_id}")
        or value(conn, f"recall_tenant:{tenant}:{platform_id}")
    )


def can_follow(conn, cid, uid):
    if not uid:
        return True
    policy = json.loads(value(conn, f"member:{cid}:{uid}", "{}"))
    return not policy.get("no_followup") and not value(conn, f"departed:{cid}:{uid}")


def _hide(conn, cid, mid):
    # Also suppress assistant replies quoting this message, including links to media.
    put(conn, f"hidden:{mid}", {"cid": cid, "at": time.time()})
    for table, prefix in (("memories", "paused"), ("identity_aliases", "retired")):
        conn.execute(
            f"""INSERT OR IGNORE INTO sys_cache(key,val)
            SELECT ? || r.id,'1' FROM {table} r WHERE r.conversation_id=?
            AND EXISTS (SELECT 1 FROM json_each(r.evidence) e
                        WHERE json_extract(e.value,'$.message_id')=?)""",
            (prefix + ":", cid, mid),
        )


def _dependents(conn, cid, roots, platform_id):
    """Follow both local and remote links. A quoting question is still its author's text."""
    from collections import defaultdict, deque

    edges = defaultdict(set)
    derived = set()
    for row in conn.execute(
        """SELECT m.id,m.role,m.source_message_id,m.content!=m.evidence_text AS enriched,
               json_extract(l.val,'$.parent_id') AS parent,
               json_extract(p.val,'$.id') AS local_parent, refs.val AS refs,
               json_extract(d.val,'$.local_id') AS reply
           FROM messages m
           LEFT JOIN sys_cache l ON l.key='link:' || m.conversation_id || ':' || m.source_message_id
           LEFT JOIN sys_cache p ON p.key='parent:' || m.conversation_id || ':' || m.id
           LEFT JOIN sys_cache refs ON refs.key='published_refs:' || m.conversation_id || ':' || m.id
           LEFT JOIN sys_cache a ON a.key='answer:' || m.conversation_id || ':' || m.source_message_id
           LEFT JOIN sys_cache d ON d.key='delivery:' || json_extract(a.val,'$')
           WHERE m.conversation_id=? AND (l.val IS NOT NULL OR p.val IS NOT NULL OR refs.val IS NOT NULL)""",
        (cid,),
    ):
        mid = row["id"]
        if row["role"] == "assistant" or row["enriched"]:
            derived.add(mid)
        if row["source_message_id"]:
            edges[mid].add(("platform", row["source_message_id"]))
        if row["parent"]:
            edges[("platform", row["parent"])].add(mid)
        if row["local_parent"]:
            edges[row["local_parent"]].add(mid)
        if row["reply"]:
            edges[mid].add(row["reply"])
        for ref in json.loads(row["refs"] or "[]"):
            edges[ref].add(mid)

    seen = set(roots)
    if platform_id:
        seen.add(("platform", platform_id))
    pending = deque(seen)
    while pending:
        for child in edges.get(pending.popleft(), ()):
            if child not in seen:
                seen.add(child)
                pending.append(child)
    return derived.intersection(seen)


def _draft_refs(draft):
    refs = set(draft.get("refs", ()))
    refs.update(e["message_id"] for e in draft.get("evidence", ()) if "message_id" in e)
    guard = draft.get("publication") or {}
    refs.update(guard.get("recent_dream_ids", ()))
    for key in guard.get("used") or ():
        item = guard["offered"][key]
        refs.update(item["refs"])
        if item.get("creation"):
            refs.add(item["creation"])
    return refs


def _filter_public(conn, cid, invalid, rev, *, names, credit_only, since, floor, stop):
    """Quarantine untraceable drafts. Preserve unrelated proof and send reservations."""

    def affected(refs, text):
        if any(name in text for name in names):
            return True
        if credit_only:
            return False
        return not refs or bool(invalid.intersection(refs))

    hidden = set()
    if not stop:
        for row in conn.execute(
            """SELECT m.id, m.content, r.val FROM messages m
               LEFT JOIN sys_cache r ON r.key='published_refs:' || m.conversation_id || ':' || m.id
               WHERE m.conversation_id=? AND m.source IN ('dream','diary')
               AND m.id>=? AND m.ts>=? ORDER BY m.id""",
            (cid, floor, since),
        ):
            if affected(json.loads(row["val"] or "[]"), row["content"]):
                hidden.add(row["id"])
                invalid.add(row["id"])

    key = f"public_materials:{cid}"
    materials = json.loads(value(conn, key, "{}"))
    if materials:
        if stop:
            conn.execute("DELETE FROM sys_cache WHERE key=?", (key,))
        else:
            for field in ("diary_candidates", "dream_candidates"):
                materials[field] = [
                    c for c in materials.get(field, ()) if not affected(c.get("refs"), str(c))
                ]
            # Keep independently supported themes, but do not reuse old prose
            # when its sources cannot be established.
            materials["recent"] = [
                row
                for row in materials.get("recent", [])
                if not affected(
                    {*row.get("refs", ()), *([row["creation"]] if row.get("creation") else [])},
                    row.get("theme", ""),
                )
            ]
            put(conn, key, materials)

    for kind in ("daily_diary", "diary", "dream"):
        key = f"daily_diary:{cid}" if kind == "daily_diary" else f"scheduled:{cid}:{kind}"
        draft = json.loads(value(conn, key, "{}"))
        if not draft:
            continue
        refs = _draft_refs(draft)
        text = (draft.get("text") or "") + (draft.get("image_prompt") or "")
        if stop or affected(refs, text):
            if kind == "daily_diary":
                conn.execute("DELETE FROM sys_cache WHERE key=?", (key,))
                continue
            if draft["status"] not in ("sending", "uncertain", "sent"):
                draft["status"] = "skipped"
            for field in ("text", "audio", "image_key", "image_prompt", "publication"):
                draft.pop(field, None)
        else:
            if guard := draft.get("publication"):
                guard["visibility"] = rev
                guard["offered"] = {k: guard["offered"][k] for k in guard.get("used") or ()}
            if kind != "daily_diary":
                draft["visibility"] = rev
                draft.pop("audio", None)
        put(conn, key, draft)
    return hidden


def invalidate(
    conn,
    cid,
    mid=None,
    *,
    stop=False,
    member_id=None,
    changed=None,
    since=0,
    platform_id="",
    campaign_id="",
):
    """Apply withdrawals and fence older snapshots in the same SQLite transaction."""
    if changed == {"no_followup"}:
        return
    policy = json.loads(value(conn, f"member:{cid}:{member_id}", "{}")) if member_id else {}
    if member_id and not any(policy.get(key) for key in changed - {"no_followup"}):
        # Relaxing a preference cannot retroactively hide more material.
        return
    rev = revision(conn, cid) + 1
    put(conn, f"visibility:{cid}", rev)
    hidden = {mid} if mid else set()
    if member_id:
        for table, kind in (("memories", "paused"), ("identity_aliases", "retired")):
            if kind not in changed:
                continue
            for rid in policy.get(kind, []):
                item = conn.execute(
                    f"SELECT evidence FROM {table} WHERE conversation_id=? AND id=?", (cid, rid)
                ).fetchone()
                if item:
                    put(conn, f"{kind}:{rid}", 1)
                    hidden.update(e["message_id"] for e in json.loads(item[0]) if "message_id" in e)

    roots = set(hidden)
    if campaign_id:
        roots.add(campaign_id)
    if roots or platform_id:
        hidden.update(_dependents(conn, cid, roots, platform_id))
    invalid = roots | hidden
    if member_id and policy.get("no_public"):
        from dafeiyu.repositories.campaign_repo import member_work_ids

        invalid.update(member_work_ids(conn, cid, member_id))
        invalid.update(
            row[0]
            for row in conn.execute(
                "SELECT id FROM messages WHERE conversation_id=? AND sender_open_id=?",
                (cid, member_id),
            )
        )
        invalid.update(_dependents(conn, cid, invalid, ""))
    names = attribution_names(conn, cid, member_id) if member_id else set()
    publications = _filter_public(
        conn,
        cid,
        invalid,
        rev,
        names=names,
        credit_only=bool(member_id and changed <= {"no_credit", "no_followup"}),
        since=since,
        floor=mid or 0,
        stop=stop,
    )
    if publications:
        hidden.update(publications)
        hidden.update(_dependents(conn, cid, publications, ""))
    for local_id in hidden:
        _hide(conn, cid, local_id)
    if hidden:
        conn.execute("UPDATE consolidation_state SET next_offset=0 WHERE conversation_id=?", (cid,))

    for section in ("reflection", "creations"):
        key = f"{section}:{cid}"
        current = json.loads(value(conn, key, "{}"))
        if not current:
            continue
        items = []
        for item in current["items"]:
            affected = hidden if section == "reflection" else invalid | hidden
            if any(e["id"] in affected for e in item["evidence"]):
                continue
            if section == "reflection":
                if item["kind"] == "intention" and (
                    stop or not can_follow(conn, cid, item["subject"])
                ):
                    continue
            else:
                if any(name in item["title"] + item["summary"] for name in names):
                    continue
                if stop:
                    item["invitation"] = ""
            items.append(item)
        current["items"] = items
        if section == "reflection":
            current["version"] = current.get("version", 0) + 1
        put(conn, key, current)
    conn.execute(
        "DELETE FROM sys_cache WHERE key IN (?,?)", (f"reflection_job:{cid}", f"life_job:{cid}")
    )


def stop_group(conn, cid, *, removed=False):
    from dafeiyu.repositories.campaign_repo import close_group

    if removed:
        invalidate(conn, cid, stop=True)
    else:
        rev = revision(conn, cid) + 1
        put(conn, f"visibility:{cid}", rev)
        # Keep committed state while fencing requests that are already running.
        for key in (
            f"life_job:{cid}",
            f"scheduled:{cid}:diary",
            f"scheduled:{cid}:dream",
            f"daily_diary:{cid}",
        ):
            current = json.loads(value(conn, key, "{}"))
            if current:
                current["visibility"] = rev
                if current.get("publication"):
                    current["publication"]["visibility"] = rev
                put(conn, key, current)
    put(conn, f"stopped:{cid}", revision(conn, cid))
    conn.execute(
        "DELETE FROM sys_cache WHERE key GLOB 'inbox:*' AND json_extract(val,'$.message.chat_id')=(SELECT chat_id FROM conversations WHERE id=?)",
        (cid,),
    )
    close_group(conn, cid)


def attribution_names(conn, cid, member_id=None):
    return {
        r[0]
        for r in conn.execute(
            """WITH members(uid) AS (
            SELECT substr(key,length('member:' || ? || ':')+1) FROM sys_cache WHERE key GLOB ?
            AND (json_extract(val,'$.no_credit') OR json_extract(val,'$.no_public'))
        ), protected(uid) AS (SELECT uid FROM members WHERE ? IS NULL OR uid=?)
        SELECT DISTINCT sender_name FROM messages WHERE conversation_id=?
          AND sender_open_id IN protected AND sender_name!=''
          UNION SELECT alias FROM identity_aliases WHERE conversation_id=? AND subject_open_id IN protected
          UNION SELECT json_extract(val,'$') FROM sys_cache JOIN protected
          ON key='credit_name:' || ? || ':' || uid""",
            (cid, f"member:{cid}:*", member_id, member_id, cid, cid, cid),
        )
        if r[0]
    }
