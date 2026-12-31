from __future__ import annotations

import asyncio
import json
import logging

from dafeiyu.domain.address import ADDRESS_CHANGES
from dafeiyu.domain.conversation import prompt_person, spoken_name
from dafeiyu.domain.reply import INTENT_GUIDANCE, REPLY_MODES, ConversationDecision
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.sqlite import Database
from dafeiyu.repositories.visibility import (
    ALIAS_VISIBLE,
    CONTEXT,
    MEMORY_VISIBLE,
    ORIGINAL,
    PUBLIC,
    publication_blocked,
    revision,
)

log = logging.getLogger("dafeiyu")

HUMAN_SOURCES = f"{ORIGINAL} AND role='user' AND source IN ('direct','observer','imported') AND content_kind IN ('text','post')"


def restricted_authors(conn, cid):
    return [
        key.split(":", 2)[2]
        for (key,) in conn.execute(
            "SELECT key FROM sys_cache WHERE key GLOB ? AND json_extract(val,'$.no_public')=1",
            (f"member:{cid}:*",),
        )
    ]


def same_scope(rows):
    """Never mix a private analysis request and material for a public story."""
    for n, row in enumerate(rows):
        if row["allow_public"] != rows[0]["allow_public"]:
            return rows[:n]
    return rows


class IdentityRepository:
    """Conversation-scoped evidence; no name-based joins or global identity updates."""

    def __init__(self, db: Database):
        self.db = db

    async def can_review(self, cid: int, version: int, *, public: bool = True) -> bool:
        def read():
            with self.db.connect() as conn:
                conn.execute("BEGIN")
                return (
                    active_group(conn, cid)
                    and revision(conn, cid) == version
                    and (not public or not publication_blocked(conn, cid))
                )

        return await asyncio.to_thread(read)

    async def begin_attempt(
        self,
        cid: int,
        date: str,
        now: float,
        budget: int,
        retry: float,
        *,
        initial_lookback_days: int = 0,
        resume_since: float | None = None,
    ):
        def write():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if not active_group(conn, cid) or publication_blocked(conn, cid):
                    return None
                conn.execute(
                    "INSERT INTO consolidation_state(conversation_id) VALUES(?) ON CONFLICT DO NOTHING",
                    (cid,),
                )
                state = dict(
                    conn.execute(
                        "SELECT * FROM consolidation_state WHERE conversation_id=?", (cid,)
                    ).fetchone()
                )
                if resume_since is not None:
                    if state["target_id"] <= state["until_id"]:
                        return None
                    if state["last_attempt"] < resume_since:
                        state["calls_today"] = 0
                if (
                    resume_since is None
                    and initial_lookback_days > 0
                    and state["until_id"] == 0
                    and state["last_success"] == 0
                ):
                    cutoff_id = conn.execute(
                        f"SELECT COALESCE(MAX(id),0) FROM messages WHERE conversation_id=? AND {HUMAN_SOURCES} AND ts<?",
                        (cid, now - initial_lookback_days * 86400),
                    ).fetchone()[0]
                    if cutoff_id > 0:
                        state["until_id"] = cutoff_id
                        conn.execute(
                            "UPDATE consolidation_state SET until_id=? WHERE conversation_id=?",
                            (cutoff_id, cid),
                        )
                if resume_since is None and state["run_date"] != date:
                    state.update(
                        run_date=date,
                        calls_today=0,
                        target_id=conn.execute(
                            f"SELECT COALESCE(MAX(id),0) FROM messages WHERE conversation_id=? AND {HUMAN_SOURCES}",
                            (cid,),
                        ).fetchone()[0],
                    )
                if (
                    state["until_id"] >= state["target_id"]
                    or state["calls_today"] >= budget
                    or (
                        state["last_attempt"] > state["last_success"]
                        and now - state["last_attempt"] < retry
                    )
                ):
                    return None
                conn.execute(
                    "UPDATE consolidation_state SET run_date=?,target_id=?,calls_today=?,last_attempt=?,last_error='' "
                    "WHERE conversation_id=?",
                    (state["run_date"], state["target_id"], state["calls_today"] + 1, now, cid),
                )
                state["visibility"] = revision(conn, cid)
                state["private_authors"] = restricted_authors(conn, cid)
                return state

        return await asyncio.to_thread(write)

    async def pending(self, cid: int, state: dict, limit: int) -> list[dict]:
        def read():
            with self.db.connect() as conn:
                return [
                    dict(r)
                    for r in conn.execute(
                        f"SELECT *, {PUBLIC} AS allow_public FROM messages WHERE conversation_id=? AND id>? AND id<=? AND {HUMAN_SOURCES} "
                        "ORDER BY id LIMIT ?",
                        (cid, state["until_id"], state["target_id"], limit),
                    )
                ]

        return await asyncio.to_thread(read)

    async def aliases(self, cid: int, subjects: set[str] | None = None) -> list[dict]:
        def read():
            with self.db.connect() as conn:
                args = [cid]
                scope = ""
                if subjects is not None:
                    if not subjects:
                        return []
                    scope = " AND subject_open_id IN (" + ",".join("?" for _ in subjects) + ")"
                    args.extend(sorted(subjects))
                rows = conn.execute(
                    "SELECT id,subject_open_id,alias,status,evidence,created_at FROM ("
                    "SELECT *,ROW_NUMBER() OVER(PARTITION BY subject_open_id,alias "
                    "ORDER BY (status='uncertain'),id DESC) AS rn FROM identity_aliases "
                    "WHERE conversation_id=?"
                    + scope
                    + f") WHERE rn=1 AND {ALIAS_VISIBLE} ORDER BY id DESC LIMIT 100",
                    args,
                ).fetchall()
            # Latest assertion per (stable ID, alias); other aliases retain their history.
            latest = {}
            for row in rows:
                latest.setdefault((row["subject_open_id"], row["alias"]), dict(row))
            return list(latest.values())

        return await asyncio.to_thread(read)

    async def fail(self, cid: int, error: str):
        def write():
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE consolidation_state SET last_error=? WHERE conversation_id=?",
                    (error, cid),
                )

        await asyncio.to_thread(write)

    async def diary_draft(self, cid: int) -> dict | None:
        """The single saved draft (latest consolidation date), whatever its readiness."""

        def read():
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT val FROM sys_cache WHERE key=?", (f"daily_diary:{cid}",)
                ).fetchone()
            return json.loads(row["val"]) if row else None

        return await asyncio.to_thread(read)

    async def diary(self, cid: int, date: str) -> dict | None:
        """Only the current day's completed snapshot may be published."""
        value = await self.diary_draft(cid)
        if value and value["date"] == date and value["ready"] and value["text"]:
            return value
        return None

    async def recent_assistant_replies(
        self, cid: int, *, since_ts: float = 0.0, limit: int = 20
    ) -> list[dict]:
        """Read-only assistant chat context for diary tone; never eligible as evidence."""

        def read():
            with self.db.connect() as conn:
                rows = conn.execute(
                    "SELECT id, content, ts, source FROM messages "
                    f"WHERE conversation_id=? AND role='assistant' AND {CONTEXT} "
                    "AND source IN ('direct','proactive') AND ts>? "
                    "ORDER BY id DESC LIMIT ?",
                    (cid, since_ts, limit),
                ).fetchall()
            items = [dict(r) for r in rows]
            items.reverse()
            return items

        return await asyncio.to_thread(read)

    @staticmethod
    def write_facts(conn, cid, aliases, cards, now, *, frozen):
        """Write evidence on the caller's transaction. Progress and publication belong to it."""
        for alias in aliases:
            conn.execute(
                "INSERT OR IGNORE INTO identity_aliases(conversation_id,subject_open_id,alias,status,evidence,created_at,source_until_id) "
                "VALUES(?,?,?,?,?,?,?)",
                (
                    cid,
                    alias["subject_id"],
                    alias["alias"],
                    alias["status"],
                    json.dumps(alias["evidence"], ensure_ascii=False),
                    now,
                    max(e["message_id"] for e in alias["evidence"]),
                ),
            )
        inserted = []
        for card in cards:
            supersedes = card.get("supersedes", [])
            ttl_days = int(card.get("ttl_days") or 0)
            evidence_ts = max(e["ts"] for e in card["evidence"])
            if ttl_days > 0:
                card_expiry = evidence_ts + ttl_days * 86400
            elif card.get("profile_category") == "current_event":
                card_expiry = evidence_ts + 30 * 86400
            else:
                card_expiry = None
            if card.get("profile_key"):
                active = conn.execute(
                    f"SELECT id,what,confidence,profile_category,expires_at,evidence,reporter_ids,source_until_id FROM memories WHERE conversation_id=? AND {MEMORY_VISIBLE} AND subject_ids=? AND profile_key=? AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at>?)",
                    (cid, json.dumps(card["subject_ids"]), card["profile_key"], now),
                ).fetchall()
                identical = next(
                    (
                        r
                        for r in active
                        if r["what"] == card["what"]
                        and r["confidence"] == card.get("confidence", "uncertain")
                    ),
                    None,
                )
                if identical is not None and not supersedes:
                    if (
                        card_expiry is not None
                        and identical["expires_at"] is not None
                        and card_expiry > identical["expires_at"]
                    ):
                        refs = json.loads(identical["evidence"])
                        refs.extend(e for e in card["evidence"] if e not in refs)
                        reporters = sorted(
                            set(json.loads(identical["reporter_ids"])) | set(card["reporter_ids"])
                        )
                        conn.execute(
                            "UPDATE memories SET expires_at=?,evidence=?,reporter_ids=?,source_until_id=? WHERE id=?",
                            (
                                card_expiry,
                                json.dumps(refs, ensure_ascii=False),
                                json.dumps(reporters),
                                max(
                                    identical["source_until_id"],
                                    max(e["message_id"] for e in card["evidence"]),
                                ),
                                identical["id"],
                            ),
                        )
                    continue  # Same claim retains its ID and embedding.
                if any(r["id"] not in supersedes for r in active) and not supersedes:
                    # A hidden/conflicting key is not permission to overwrite. Keep a pending claim,
                    # with its evidence, instead of blocking unrelated events indefinitely.
                    card = {**card, "confidence": "uncertain", "kind": "hearsay"}
                count = conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE conversation_id=? AND subject_ids=? AND profile_key!='' "
                    "AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at>?)",
                    (cid, json.dumps(card["subject_ids"]), now),
                ).fetchone()[0]
                if count >= 64 and not supersedes:
                    card = {
                        **card,
                        "profile_key": "",
                        "profile_category": "",
                        "confidence": "uncertain",
                        "kind": "hearsay",
                    }
            cur = conn.execute(
                "INSERT INTO memories(conversation_id,kind,when_text,who,what,vibe,hooks,created_at,source_until_id,"
                "subject_ids,reporter_ids,evidence,origin,profile_key,profile_category,confidence,expires_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?, 'daily',?,?,?,?)",
                (
                    cid,
                    card["kind"],
                    card.get("when", ""),
                    card.get("who", ""),
                    card["what"],
                    card.get("vibe", ""),
                    card.get("hooks", ""),
                    now,
                    max(e["message_id"] for e in card["evidence"]),
                    json.dumps(card["subject_ids"]),
                    json.dumps(card["reporter_ids"]),
                    json.dumps(card["evidence"], ensure_ascii=False),
                    card.get("profile_key", ""),
                    card.get("profile_category", ""),
                    card.get("confidence", "uncertain"),
                    card_expiry,
                ),
            )
            for old_id in supersedes:
                updated = conn.execute(
                    "UPDATE memories SET superseded_by=? WHERE id=? AND conversation_id=? AND subject_ids=? AND profile_key=? AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at>?)",
                    (
                        cur.lastrowid,
                        old_id,
                        cid,
                        json.dumps(card["subject_ids"]),
                        card["profile_key"],
                        frozen,
                    ),
                )
                if updated.rowcount != 1:
                    raise ValueError("stale or cross-subject supersession")
            inserted.append((cur.lastrowid, card))
        return inserted

    async def commit(
        self,
        cid: int,
        state: dict,
        until: int,
        offset: int,
        aliases: list[dict],
        cards: list[dict],
        now: float,
        *,
        diary: dict | None,
    ) -> list[tuple[int, dict]]:
        def write():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                current = conn.execute(
                    "SELECT until_id,next_offset FROM consolidation_state WHERE conversation_id=?",
                    (cid,),
                ).fetchone()
                if (
                    not active_group(conn, cid)
                    or publication_blocked(conn, cid)
                    or revision(conn, cid) != state.get("visibility", 0)
                ):
                    raise ValueError("source permissions changed")
                if (current["until_id"], current["next_offset"]) != (
                    state["until_id"],
                    state["next_offset"],
                ):
                    raise ValueError("stale consolidation snapshot")
                if until < state["until_id"] or until > state["target_id"]:
                    raise ValueError("invalid consolidation checkpoint")
                inserted = self.write_facts(conn, cid, aliases, cards, now, frozen=now)
                conn.execute(
                    "UPDATE consolidation_state SET until_id=?,next_offset=?,last_success=?,last_error='' WHERE conversation_id=?",
                    (until, offset, now, cid),
                )
                key = f"daily_diary:{cid}"
                old = conn.execute("SELECT val FROM sys_cache WHERE key=?", (key,)).fetchone()
                draft = json.loads(old["val"]) if old else None
                if draft is None or draft["date"] != state["run_date"]:
                    draft = {"date": state["run_date"], "text": "", "evidence": []}
                if diary is not None:
                    draft.update(diary)
                draft.update(ready=until == state["target_id"] and offset == 0)
                conn.execute(
                    "INSERT OR REPLACE INTO sys_cache(key,val,expires_at) VALUES(?,?,NULL)",
                    (key, json.dumps(draft, ensure_ascii=False)),
                )
                return inserted

        return await asyncio.to_thread(write)

    async def render(self, cid: int, subjects: set[str], people: dict[str, str]) -> str:
        rows = await self.aliases(cid, subjects)
        if not rows:
            return ""
        data = [
            {
                "subject_id": prompt_person(people, row["subject_open_id"]),
                "alias": row["alias"],
                "status": row["status"],
            }
            for row in rows
        ]
        while len(json.dumps(data, ensure_ascii=False)) > 4000:
            data.pop()
        return (
            "\n【本会话身份线索；别名不是唯一键，uncertain 未确认，retired 为旧称；不要向用户展示 ID】\n"
            + json.dumps(data, ensure_ascii=False)
        )

    async def decide_conversation(
        self,
        cid: int,
        llm,
        current: list[dict],
        history: list[dict],
        fallback: set[str],
        timeout: float = 8.0,
        *,
        prompt: str,
        pending_topic: str = "",
        hints=None,
        address_rules=None,
        expected_revision: int | None = None,
    ) -> ConversationDecision:
        """One bounded semantic decision; no other people's facts in the input."""
        aliases = await self.aliases(cid)
        aliases = [{k: r[k] for k in ("subject_open_id", "alias", "status")} for r in aliases][:40]
        if address_rules:
            current_names = [
                {"subject_open_id": oid, "alias": rule.preferred, "status": "preferred"}
                for oid, rule in address_rules.items()
                if rule.preferred
                and rule.choice("")
                and (oid in fallback or any(rule.preferred in msg["text"] for msg in current))
            ]
            aliases = current_names + aliases
        recent = [
            {
                k: row.get(k, "")
                for k in ("role", "sender_open_id", "sender_name", "content", "mentions", "ts")
            }
            for row in history[-8:]
        ]
        for row in recent:
            row["content"] = row["content"][:500]
            row["sender_name"] = spoken_name(row["sender_name"], row["sender_open_id"])
        candidates = set(fallback)
        candidates.update(r["subject_open_id"] for r in aliases)
        candidates.update(r["sender_open_id"] for r in recent if r["sender_open_id"])
        candidates.update(m.get("open_id", "") for r in recent for m in (r.get("mentions") or []))
        candidates.discard("")
        payload = {
            "aliases": aliases,
            "recent": recent,
            "current": current,
            "candidate_ids": sorted(candidates),
            "pending_proactive_topic": pending_topic,
        }
        if hints:
            payload["reflection"] = hints.payload()
            prompt += hints.instruction
        # Keep full IDs and current turns; omit whole older context records, never half JSON.
        while len(json.dumps(payload, ensure_ascii=False)) > 10000 and payload["recent"]:
            payload["recent"].pop(0)
        while len(json.dumps(payload, ensure_ascii=False)) > 10000 and payload["aliases"]:
            payload["aliases"].pop()
        if len(json.dumps(payload, ensure_ascii=False)) > 10000:
            return ConversationDecision(
                fallback, "\n【人物检索范围不足：不要猜测未明确对象，必要时澄清。】"
            )
        candidates = set(fallback) | {r["subject_open_id"] for r in payload["aliases"]}
        candidates.update(r["sender_open_id"] for r in payload["recent"] if r["sender_open_id"])
        candidates.update(
            m.get("open_id", "") for r in payload["recent"] for m in (r.get("mentions") or [])
        )
        candidates.discard("")
        payload["candidate_ids"] = sorted(candidates)
        if expected_revision is not None and not await self.can_review(
            cid, expected_revision, public=False
        ):
            raise DeliveryRejected("context changed before decision")
        try:
            raw = await asyncio.wait_for(
                llm.chat_json(
                    [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    max_tokens=450,
                    decision=True,
                    temperature=0.0,
                    prompt_cache_key=f"dafeiyu:decision:{cid}",
                    response_schema={
                        "type": "object",
                        "properties": {
                            **({"reflection": hints.schema} if hints else {}),
                            "changes": ADDRESS_CHANGES,
                            "need_evidence": {"type": "boolean"},
                            "subject_ids": {"type": "array", "items": {"type": "string"}},
                            "ambiguous": {"type": "boolean"},
                            "intent": {"type": "string", "enum": sorted(INTENT_GUIDANCE)},
                            "reply_mode": {"type": "string", "enum": sorted(REPLY_MODES)},
                            "need_memory": {"type": "boolean"},
                            "memory_query": {"type": "string"},
                            "need_web_search": {"type": "boolean"},
                            "proactive_answered": {"type": "boolean"},
                        },
                        "required": [
                            "changes",
                            "need_evidence",
                            "subject_ids",
                            "ambiguous",
                            "intent",
                            "reply_mode",
                            "need_memory",
                            "memory_query",
                            "need_web_search",
                            "proactive_answered",
                        ],
                    },
                ),
                timeout=timeout,
            )
            data = json.loads(raw)
            changes = data.pop("changes")
            evidence = data.pop("need_evidence")
            if type(evidence) is not bool or not isinstance(changes, list):
                raise ValueError("invalid changes or evidence request")
            selection = data.pop("reflection", None) if hints else None
            if not isinstance(data, dict) or set(data) != {
                "subject_ids",
                "ambiguous",
                "intent",
                "reply_mode",
                "need_memory",
                "memory_query",
                "need_web_search",
                "proactive_answered",
            }:
                raise ValueError("invalid routing result")
            ids = data["subject_ids"]
            if (
                type(data["ambiguous"]) is not bool
                or type(data["need_memory"]) is not bool
                or type(data["need_web_search"]) is not bool
                or not isinstance(ids, list)
                or len(ids) > 6
                or any(not isinstance(oid, str) or oid not in candidates for oid in ids)
            ):
                raise ValueError("unknown routing subject")
            if (
                data["intent"] not in INTENT_GUIDANCE
                or data["reply_mode"] not in REPLY_MODES
                or not isinstance(data["memory_query"], str)
                or len(data["memory_query"]) > 500
                or type(data["proactive_answered"]) is not bool
            ):
                raise ValueError("invalid dialogue decision")
            ambiguity = data["ambiguous"]
            if hints and not ambiguity:
                hints.select(selection)
            need_memory = not ambiguity and (data["need_memory"] or evidence)
            return ConversationDecision(
                set() if ambiguity else set(ids),
                "\n【人物指代尚不明确：不要套用其他人的个人信息，应自然询问说的是哪位。】"
                if ambiguity
                else "",
                data["intent"],
                data["reply_mode"],
                "" if not need_memory else data["memory_query"].strip(),
                bool(pending_topic and data["proactive_answered"]),
                need_memory=need_memory,
                need_web_search=data["need_web_search"],
                changes=tuple(changes),
                need_evidence=evidence and not ambiguity,
            )
        except Exception as exc:
            log.info(
                "dialogue decision unavailable conversation=%d error=%s", cid, type(exc).__name__
            )
            return ConversationDecision(
                fallback,
                "\n【人物路由暂不可用：只采用明确当前/提及ID，不猜测其他人的个人信息。】",
            )
