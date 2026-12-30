"""Feishu links, delivery reservations and anonymous reaction summaries in schema 3."""

import hashlib
import json
import time
import uuid
from collections import Counter

from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.conversation_repo import AdmissionPending, active_group
from dafeiyu.repositories.sqlite import run_io
from dafeiyu.repositories.visibility import (
    publication_blocked,
    put,
    recalled,
    revision,
    value,
    visible,
)


def identifier(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def inbox_key(chat, mid):
    return "inbox:" + identifier(chat, mid)


def record_links(conn, cid, mid, platform_id, parent_id, root_id, thread_id, file_key):
    if not platform_id:
        return
    link = dict(
        id=mid, parent_id=parent_id, root_id=root_id, thread_id=thread_id, file_key=file_key
    )
    put(conn, f"link:{cid}:{platform_id}", link)
    key = f"owner:{platform_id}"
    if int(value(conn, key, cid)) != cid:
        # Ambiguous global IDs must never resolve feedback across conversations.
        cid = 0
    put(conn, key, cid)


def with_links(conn, row):
    item = dict(row)
    key = f"link:{row['conversation_id']}:{row['source_message_id']}"
    link = json.loads(value(conn, key, "{}"))
    for name in ("parent_id", "root_id", "thread_id", "file_key"):
        item[name] = link.get(name, "")
    return item


def reaction_target(conn, tenant, platform_id):
    owner = value(conn, f"owner:{platform_id}")
    if owner is not None:
        cid = int(owner)
    else:
        campaign = json.loads(value(conn, f"campaign_message:{platform_id}", "{}"))
        cid = campaign.get("cid")
        if not cid:
            rows = conn.execute(
                "SELECT DISTINCT conversation_id FROM messages WHERE source_message_id=? LIMIT 2",
                (platform_id,),
            ).fetchall()
            if len(rows) != 1:
                return None
            cid = rows[0][0]
    row = conn.execute("SELECT chat_id FROM conversations WHERE id=?", (cid,)).fetchone()
    if row and value(conn, f"tenant:{row[0]}") == tenant:
        return cid, row[0]


def reaction(conn, tenant, event, add):
    mid, uid, emoji = event["mid"], event["uid"], event["emoji"]
    target = reaction_target(conn, tenant, mid)
    if not target:
        return False
    cid, chat = target
    if (
        (event.get("chat") and event["chat"] != chat)
        or (add and not active_group(conn, cid))
        or recalled(conn, chat, mid)
    ):
        return True
    actor = identifier(cid, mid, uid)
    key = f"reaction:{cid}:{identifier(mid)}:{actor}:{emoji}"
    previous = json.loads(value(conn, key, "{}"))
    stamp = event["at"]
    if stamp < previous.get("at", 0) or (
        stamp == previous.get("at") and (add or not previous.get("add"))
    ):
        return True
    # An unresolvable same-time conflict is not positive feedback.
    data = dict(at=stamp, add=add, actor=actor, emoji=emoji, mid=mid, received=time.time())
    conn.execute(
        "INSERT OR REPLACE INTO sys_cache(key,val,expires_at) VALUES(?,?,?)",
        (key, json.dumps(data), time.time() + 7 * 86400),
    )
    return True


def summary(conn, cid, platform_id):
    rows = conn.execute(
        "SELECT val FROM sys_cache WHERE key GLOB ? AND expires_at>?",
        (f"reaction:{cid}:{identifier(platform_id)}:*", time.time()),
    )
    actors, counts = set(), Counter()
    for row in rows:
        entry = json.loads(row[0])
        if entry["add"]:
            actors.add(entry["actor"])
            counts[entry["emoji"]] += 1
    return dict(people=len(actors), reactions=dict(counts))


class FeishuRecords:
    def __init__(self, db):
        self.db = db

    async def restricted_publication(self, cid):
        def read():
            with self.db.connect() as conn:
                return bool(
                    conn.execute(
                        """SELECT 1 FROM sys_cache WHERE key GLOB ? AND (json_extract(val,'$.no_public') OR json_extract(val,'$.no_credit')) LIMIT 1""",
                        (f"member:{cid}:*",),
                    ).fetchone()
                )

        return await run_io(read)

    async def visibility_revision(self, cid):
        def read():
            with self.db.connect() as conn:
                return revision(conn, cid)

        return await run_io(read)

    async def is_recalled(self, cid, platform_id):
        def read():
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT chat_id FROM conversations WHERE id=?", (cid,)
                ).fetchone()
                if not row or recalled(conn, row[0], platform_id):
                    return True
                link = json.loads(value(conn, f"link:{cid}:{platform_id}", "{}"))
                if link:
                    return bool(
                        value(conn, f"hidden:{link['id']}")
                        or value(conn, f"transient:{link['id']}")
                    )
                # Schema-3 messages from before link tracking can also be paused.
                return bool(
                    conn.execute(
                        """SELECT 1 FROM messages JOIN sys_cache ON key='hidden:' || id
                       WHERE conversation_id=? AND source_message_id=? LIMIT 1""",
                        (cid, platform_id),
                    ).fetchone()
                )

        return await run_io(read)

    async def engagement(self, cid):
        """Compare active reactions with genuine originals over the retention window."""
        from dafeiyu.repositories.reflection_repo import HUMAN

        def read():
            now = time.time()
            with self.db.connect() as conn:
                conn.execute("BEGIN")
                messages, authors = conn.execute(
                    f"""SELECT COUNT(*),COUNT(DISTINCT sender_open_id)
                       FROM messages WHERE conversation_id=? AND ts BETWEEN ? AND ? AND {HUMAN}""",
                    (cid, now - 7 * 86400, now),
                ).fetchone()
                active, targets = conn.execute(
                    """SELECT COUNT(*),COUNT(DISTINCT json_extract(val,'$.mid'))
                       FROM sys_cache WHERE key GLOB ? AND expires_at>?
                       AND json_extract(val,'$.add')=1""",
                    (f"reaction:{cid}:*", now),
                ).fetchone()
            return dict(
                text_messages=messages,
                speakers=authors,
                active_reactions=active,
                reacted_messages=targets,
            )

        return await run_io(read)

    async def delivery_review(self, cid, limit):
        def read():
            with self.db.connect() as conn:
                rows = conn.execute(
                    """SELECT key,val FROM sys_cache WHERE key GLOB 'delivery:*'
                       AND json_extract(val,'$.cid')=? ORDER BY rowid DESC LIMIT ?""",
                    (cid, limit),
                )
                result = []
                for row in rows:
                    data = json.loads(row["val"])
                    hidden = bool(value(conn, f"hidden:{data.get('local_id')}"))
                    result.append(dict(uuid=row["key"].split(":")[1], hidden=hidden, **data))
                return result

        return await run_io(read)

    async def feedback(self, cid, platform_ids):
        def read():
            with self.db.connect() as conn:
                return {
                    mid: info
                    for mid in platform_ids
                    if mid and (info := summary(conn, cid, mid))["people"]
                }

        return await run_io(read)

    async def begin_delivery(
        self,
        cid,
        kind,
        reply_to="",
        *,
        source="",
        linked_id=0,
        visibility_revision=None,
        batch_ids=(),
        refs=(),
    ):
        def reserve():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                rev = revision(conn, cid)
                if not active_group(conn, cid) or (
                    visibility_revision is not None and visibility_revision != rev
                ):
                    raise DeliveryRejected("stale or inactive group")
                chat = conn.execute(
                    "SELECT chat_id FROM conversations WHERE id=?", (cid,)
                ).fetchone()[0]
                if recalled(conn, chat, reply_to):
                    raise DeliveryRejected("recalled target")
                if source in ("dream", "diary", "proactive") and publication_blocked(conn, cid):
                    raise DeliveryRejected("unreviewed inputs")
                for ref in refs:
                    if isinstance(ref, str):
                        from dafeiyu.repositories.campaign_repo import available_work

                        if not available_work(conn, cid, ref, writing=source in ("dream", "diary")):
                            raise DeliveryRejected("withdrawn work")
                    elif not visible(conn, cid, ref):
                        raise DeliveryRejected("withdrawn source")
                delivery_id = uuid.uuid4().hex
                if source == "direct" and reply_to and not linked_id:
                    # Text and voice are mutually exclusive renderings of a single reply.
                    key = f"answer:{cid}:{reply_to}"
                    previous = value(conn, key)
                    if previous:
                        delivery_id = json.loads(previous)
                        entry = json.loads(value(conn, f"delivery:{delivery_id}"))
                        if entry["status"] != "rejected":
                            raise DeliveryRejected("delivery already reserved")
                    for mid in set(batch_ids) | {reply_to}:
                        if recalled(conn, chat, mid) or (
                            mid != reply_to and value(conn, f"answer:{cid}:{mid}")
                        ):
                            raise DeliveryRejected("stale batch")
                        put(conn, f"answer:{cid}:{mid}", delivery_id)
                put(
                    conn,
                    f"delivery:{delivery_id}",
                    dict(
                        cid=cid,
                        kind=kind,
                        source=source,
                        reply_to=reply_to,
                        linked_id=linked_id,
                        revision=rev,
                        status="uncertain",
                        created=time.time(),
                    ),
                )
                # Allow the recovery loop to recheck membership after an ambiguous
                # request, even when the network task never returned.
                put(conn, f"verify_delivery:{delivery_id}", dict(cid=cid, due=time.time() + 90))
                return delivery_id

        return await run_io(reserve)

    async def finish_delivery(self, uuid, platform_id, local_id=0):
        def finish():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                key = f"delivery:{uuid}"
                entry = json.loads(value(conn, key))
                cid = entry["cid"]
                if platform_id:
                    if (
                        not platform_id.strip()
                        or entry.get("platform_id", platform_id) != platform_id
                    ):
                        raise ValueError("invalid platform receipt")
                    entry.update(platform_id=platform_id, local_id=local_id or entry["linked_id"])
                    if entry["local_id"]:
                        entry["status"] = "sent"
                        chat = conn.execute(
                            "SELECT chat_id FROM conversations WHERE id=?", (cid,)
                        ).fetchone()[0]
                        if not entry["linked_id"] and (
                            entry["revision"] != revision(conn, cid)
                            or recalled(conn, chat, platform_id)
                        ):
                            put(
                                conn, f"hidden:{entry['local_id']}", {"cid": cid, "at": time.time()}
                            )
                    if entry["source"] in {"diary", "dream"}:
                        conn.execute(
                            "INSERT OR REPLACE INTO sys_cache(key,val) VALUES(?,?)",
                            (f"publication_status:{cid}:{platform_id}", entry["status"]),
                        )
                    if not value(conn, f"link:{cid}:{platform_id}"):
                        record_links(
                            conn, cid, entry["local_id"], platform_id, entry["reply_to"], "", "", ""
                        )
                else:
                    entry["status"] = "rejected"
                put(conn, key, entry)
                if entry["status"] != "uncertain":
                    conn.execute("DELETE FROM sys_cache WHERE key=?", (f"verify_delivery:{uuid}",))

        await run_io(finish)

    async def reject_delivery(self, uuid):
        await self.finish_delivery(uuid, "")

    async def already_handled(self, cid, mid):
        def check():
            with self.db.connect() as conn:
                return bool(value(conn, f"answer:{cid}:{mid}"))

        return await run_io(check)

    async def stopped_since(self, cid, accepted_revision):
        def read():
            with self.db.connect() as conn:
                return int(value(conn, f"stopped:{cid}", 0)) > accepted_revision

        return await run_io(read)

    async def check_inputs(self, cid, expected, items=(), *, public=False):
        """One group-scoped snapshot for downstream model calls."""

        def read():
            with self.db.connect() as conn:
                conn.execute("BEGIN")
                return (
                    active_group(conn, cid)
                    and revision(conn, cid) == expected
                    and (not public or not publication_blocked(conn, cid))
                    and not any(
                        recalled(conn, item.chat_id, source)
                        for item in items
                        for source in (item.message_id, item.media_source_id)
                        if source
                    )
                )

        if not await run_io(read):
            raise DeliveryRejected("input changed")

    async def preferences_from_text(self, item):
        """Only unambiguous first-person commands. Never interpret transcripts or quotes."""
        import re

        from dafeiyu.repositories.campaign_repo import revoke_contributions
        from dafeiyu.repositories.house_repo import set_member_policy

        if item.content_kind not in ("text", "post"):
            return
        text = (item.evidence_text or "").strip(" ，,。！!~～")
        changes = {}
        if re.fullmatch(r"(?:请)?(?:别|不要)(?:再)?(?:主动)?(?:追问我|问我|跟进我的事)", text):
            changes["no_followup"] = True
        if re.fullmatch(
            r"(?:请)?(?:别|不要)(?:在(?:日记|梦境|梦)里)?(?:给我署名|署我的名|写我的名字|写我名字|提我的名字)",
            text,
        ):
            changes["no_credit"] = True
        if re.fullmatch(
            r"(?:请)?(?:别|不要)(?:再)?(?:把我(?:的事|说的话)?写进(?:日记|梦境|梦)(?:里)?|在(?:日记|梦境|梦)里写我)",
            text,
        ):
            changes["no_public"] = True
        withdraw = re.fullmatch(
            r"(?:请)?(?:撤回|移除|删除)我(?:的)?(?:全部|所有|整个)(?:投稿|作品贡献)", text
        )

        def apply():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                cid = item.conversation_id
                if value(conn, f"verify:{item.chat_id}"):
                    raise AdmissionPending
                if not active_group(conn, cid, item.chat_id) or recalled(
                    conn, item.chat_id, item.message_id
                ):
                    return
                # Mark this inbox item reviewed only in the same transaction
                # that applies its restrictions. A rollback preserves the block.
                conn.execute(
                    "UPDATE sys_cache SET val=json_set(val,'$.reviewed',1) WHERE key=?",
                    (inbox_key(item.chat_id, item.message_id),),
                )
                if not changes and not withdraw:
                    return
                if not conn.execute(
                    "INSERT OR IGNORE INTO sys_cache(key,val) VALUES(?,'1')",
                    (f"member_action:{cid}:{item.message_id}",),
                ).rowcount:
                    return
                if withdraw:
                    revoke_contributions(conn, cid, item.sender_open_id, at=item.sent_at)
                if changes:
                    if item.sender_name:
                        put(conn, f"credit_name:{cid}:{item.sender_open_id}", item.sender_name)
                    set_member_policy(conn, cid, item.sender_open_id, **changes)

        await run_io(apply)


def daily_feedback(conn, cid, frozen, scope=None):
    """Freeze only unseen source versions. A truncated batch never acknowledges its tail."""
    from dafeiyu.repositories.campaign_repo import feedback
    from dafeiyu.repositories.visibility import CONTEXT, PUBLIC

    # A previous timestamp represents work already committed before versioned receipts.
    after = float(value(conn, f"interaction_until:{cid}", 0))
    pending = []
    for item in feedback(conn, cid, after, frozen, with_source=True, scope=scope):
        key = f"activity_done:{cid}:{item.pop('_source')}"
        version = str(item.pop("_version"))
        if value(conn, key) != version:
            pending.append(dict(item, _key=key, _version=version, _at=item["at"]))

    rows = conn.execute(
        """SELECT json_extract(val,'$.mid') AS mid,
                  MAX(json_extract(val,'$.received')) AS received, MAX(expires_at) AS expires
           FROM sys_cache WHERE key GLOB ? AND expires_at>? GROUP BY mid
           HAVING received>? AND received<=? ORDER BY received,mid""",
        (f"reaction:{cid}:*", frozen, after, frozen),
    )
    for row in rows:
        mid = row["mid"]
        key = f"reaction_done:{cid}:{identifier(mid)}"
        info = summary(conn, cid, mid)
        version = identifier(row["received"], info["people"], sorted(info["reactions"].items()))
        if not info["people"] or value(conn, key) == version:
            continue
        link = json.loads(value(conn, f"link:{cid}:{mid}", "{}"))
        target = conn.execute(
            f"""SELECT id,source FROM messages WHERE conversation_id=?
                AND (id=? OR source_message_id=?) AND {CONTEXT} AND {PUBLIC} LIMIT 1""",
            (cid, link.get("id"), mid),
        ).fetchone()
        if target:
            pending.append(
                dict(
                    kind="reaction",
                    target=f"M{target[0]}",
                    source=target[1],
                    **info,
                    _key=key,
                    _version=version,
                    _at=row["received"],
                    _expires=row["expires"],
                )
            )
    return sorted(pending, key=lambda i: (i["_at"], i["_key"]))[:30]
