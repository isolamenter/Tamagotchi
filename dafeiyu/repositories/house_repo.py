"""Member-facing projections. Never return chat rows, evidence, internal notes or file keys."""

import json
import time

from dafeiyu.domain.publication import publishable
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.creation_repo import load_creations
from dafeiyu.repositories.reflection_repo import read, write
from dafeiyu.repositories.visibility import (
    ALIAS_VISIBLE,
    MEMORY_VISIBLE,
    VISIBLE,
    invalidate,
    publication_blocked,
    value,
    visible,
)

PREFERENCES = ("no_credit", "no_public", "no_followup")


def member_policy(conn, cid, open_id):
    return {
        **dict.fromkeys(PREFERENCES, False),
        "paused": [],
        "retired": [],
        "version": 0,
        **read(conn, f"member:{cid}:{open_id}"),
    }


def set_member_policy(conn, cid, open_id, **changes):
    """Caller owns the transaction. A late draft cannot outlive an accepted restriction."""
    policy = member_policy(conn, cid, open_id)
    changed = {k for k, v in changes.items() if policy[k] != v}
    if changed:
        policy.update(**changes, version=policy["version"] + 1)
        write(conn, f"member:{cid}:{open_id}", policy)
        invalidate(conn, cid, member_id=open_id, changed=changed)
    return policy


def _self_evidence(conn, cid, user, evidence):
    refs = json.loads(evidence)
    return bool(refs) and all(
        ref.get("relation") == "self"
        and not ref.get("legacy_unverified")
        and ref.get("reporter_id") == user
        and conn.execute(
            f"""SELECT 1 FROM messages WHERE conversation_id=? AND id=? AND sender_open_id=?
                AND role='user' AND content_kind IN ('text','post') AND {VISIBLE}
                AND length(?)>0 AND instr(evidence_text,?)>0""",
            (cid, ref["message_id"], user, ref.get("quote"), ref.get("quote")),
        ).fetchone()
        for ref in refs
    )


def _facts(conn, cid, user):
    subject = json.dumps([user])
    facts = conn.execute(
        f"""SELECT 'fact' AS kind,id,what AS text,evidence,source_until_id AS version
        FROM memories WHERE conversation_id=? AND subject_ids=? AND reporter_ids=?
        AND origin='daily' AND confidence='confirmed' AND kind='reality'
        AND profile_key!='' AND profile_category!='relationship' AND superseded_by IS NULL
        AND (expires_at IS NULL OR expires_at>?) AND {MEMORY_VISIBLE} ORDER BY id DESC""",
        (cid, subject, subject, time.time()),
    )
    aliases = conn.execute(
        f"""SELECT 'alias' AS kind,id,alias AS text,evidence,source_until_id AS version
        FROM identity_aliases a WHERE conversation_id=? AND subject_open_id=?
        AND status='confirmed' AND {ALIAS_VISIBLE} AND NOT EXISTS(
            SELECT 1 FROM identity_aliases b WHERE a.conversation_id=b.conversation_id
            AND a.subject_open_id=b.subject_open_id AND a.alias=b.alias AND b.id>a.id)
        ORDER BY id DESC""",
        (cid, user),
    )
    for rows in (aliases, facts):
        for row in rows:
            if _self_evidence(conn, cid, user, row["evidence"]):
                yield {k: row[k] for k in ("id", "kind", "text", "version")}


def _works(conn, cid):
    if publication_blocked(conn, cid):
        return
    for work in load_creations(conn, cid, time.time()):
        mark = work["published"]
        if (
            mark
            and mark["revision"] == work["revision"]
            and next(_journal(conn, cid, mark["sent"]), None)
            and all(visible(conn, cid, ref["id"]) for ref in work["evidence"])
            and publishable(work["title"] + work["summary"], "creation")
        ):
            yield {k: work[k] for k in ("title", "summary", "kind")}


def _journal(conn, cid, mid=None):
    # Only pair attachments by receipt, conversation AND actual text version.
    if publication_blocked(conn, cid):
        return
    condition = "AND id=?" if mid is not None else ""
    yield from conn.execute(
        f"""SELECT id,source,ts,content,
            (SELECT image_key FROM published_cards p WHERE p.conversation_id=m.conversation_id
             AND p.message_id=m.source_message_id AND p.content=m.content LIMIT 1) AS image,
            (SELECT json_extract(val,'$.file_key') FROM sys_cache
             WHERE key='narration:' || m.conversation_id || ':' || m.source_message_id) AS audio
            FROM messages m WHERE conversation_id=? AND role='assistant'
            AND source IN ('diary','dream') AND length(trim(source_message_id))>0
            AND NOT EXISTS(SELECT 1 FROM sys_cache
              WHERE key='publication_status:' || m.conversation_id || ':' || m.source_message_id
              AND val!='sent')
            AND {VISIBLE} {condition} ORDER BY id DESC LIMIT 100""",
        (cid, mid) if mid is not None else (cid,),
    )


class HouseRepository:
    def __init__(self, db, config):
        self.db, self.config = db, config

    def _check(self, conn, cid, chat, user=""):
        if (
            not self.config.house_url
            or not self.config.feishu_tenant_key
            or value(conn, f"tenant:{chat}") != self.config.feishu_tenant_key
            or not active_group(conn, cid, chat)
            or (user and value(conn, f"departed:{cid}:{user}"))
        ):
            raise PermissionError

    def check(self, cid, chat, user=""):
        with self.db.connect() as conn:
            self._check(conn, cid, chat, user)

    def book(self, cid, chat, user, campaigns=None):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE" if campaigns else "BEGIN")
            self._check(conn, cid, chat, user)
            # Read the public works and adopted names under one snapshot. A
            # withdrawal cannot interleave between two independent lookups.
            activities = campaigns.list_in_transaction(conn, cid, user) if campaigns else []
            works = list(_works(conn, cid)) if self.config.daily_life_enabled else []
            works.extend(
                {"kind": "work", "title": item["result"], "summary": item["title"]}
                for item in activities
                if item["kind"] == "naming" and item["status"] == "closed" and item["result"]
            )
            return {
                "entries": [
                    dict(
                        id=row["id"],
                        kind=row["source"],
                        ts=row["ts"],
                        text=row["content"],
                        image=bool(row["image"]),
                        audio=bool(row["audio"]),
                    )
                    for row in _journal(conn, cid)
                ],
                "works": works,
                "campaigns": activities,
            }

    def attachment(self, cid, chat, user, mid, kind):
        with self.db.connect() as conn:
            conn.execute("BEGIN")
            self._check(conn, cid, chat, user)
            entry = next(_journal(conn, cid, mid), None)
            return entry[kind] if entry else None

    def personal(self, cid, chat, user):
        with self.db.connect() as conn:
            conn.execute("BEGIN")
            self._check(conn, cid, chat, user)
            policy = member_policy(conn, cid, user)
            return {
                "preferences": {k: policy[k] for k in (*PREFERENCES, "version")},
                "facts": list(_facts(conn, cid, user)),
                "pending": len(policy["paused"]) + len(policy["retired"]),
            }

    def update(self, cid, chat, user, changes, name=""):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check(conn, cid, chat, user)
            if name:
                write(conn, f"credit_name:{cid}:{user}", name)
            old = member_policy(conn, cid, user)
            version = changes["version"]
            if "kind" not in changes:
                if old["version"] != version:
                    raise ValueError("偏好已更新，请刷新后再试")
                set_member_policy(conn, cid, user, **{k: changes[k] for k in PREFERENCES})
                return "已保存本群偏好"
            kind, rid = changes["kind"], changes["id"]
            if not any(
                f["kind"] == kind and f["id"] == rid and f["version"] == version
                for f in _facts(conn, cid, user)
            ):
                raise ValueError("记录不可用或已变更，请刷新后再试")
            if changes["action"] == "correct" and not changes["text"].strip():
                raise ValueError("请填写更正内容")
            key = "retired" if kind == "alias" else "paused"
            write(
                conn,
                f"correction:{cid}:{user}:{kind}:{rid}",
                {
                    "source": "member",
                    "version": version,
                    "at": time.time(),
                    "action": changes["action"],
                    "text": changes["text"].strip(),
                },
            )
            set_member_policy(conn, cid, user, **{key: [*old[key], rid]})
            return "已停止使用，事实待核对"
