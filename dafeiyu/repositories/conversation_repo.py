from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable

from dafeiyu.domain.state import StateDomain
from dafeiyu.repositories.sqlite import Database
from dafeiyu.repositories.visibility import CONTEXT, stop_group, value
from dafeiyu.runtime import RuntimeState

log = logging.getLogger("dafeiyu")


class AdmissionPending(Exception):
    """An inbox item must wait for membership or an earlier mention."""


# Schema 3 already stored chat_type:<cid> for groups and private conversations.
# Rows created without type information need an explicit group event first.
CHAT_TYPES = """SELECT c.id, c.chat_id, CASE WHEN t.val='group' AND EXISTS(
    SELECT 1 FROM sys_cache WHERE key IN ('absent:' || c.chat_id,'verify:' || c.chat_id)) THEN 'absent' ELSE t.val END AS chat_type
    FROM conversations c LEFT JOIN sys_cache t ON t.key='chat_type:' || c.id"""


def _group_chat_id(conn, cid: int) -> str | None:
    row = conn.execute(CHAT_TYPES + " WHERE c.id=? AND chat_type='group'", (cid,)).fetchone()
    return row["chat_id"] if row else None


def active_group(conn, cid: int, chat_id: str | None = None) -> bool:
    actual = _group_chat_id(conn, cid)
    return actual is not None and (chat_id is None or actual == chat_id)


class ConversationRepository:
    def __init__(self, db: Database, state_domain: StateDomain, runtime: RuntimeState):
        self.db, self.state_domain, self.runtime = db, state_domain, runtime

    def _get_or_create_conversation(self, chat_id: str, pending_key: str) -> int | None:
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if pending_key and not value(conn, pending_key):
                return None
            if value(conn, f"absent:{chat_id}"):
                return None
            if value(conn, f"verify:{chat_id}"):
                raise AdmissionPending
            created = conn.execute(
                "INSERT INTO conversations(chat_id,created_at,last_update_ts) VALUES(?,?,?) ON CONFLICT(chat_id) DO NOTHING",
                (chat_id, time.time(), time.time()),
            )
            if created.rowcount:
                conn.execute(
                    "INSERT INTO sys_cache(key,val) VALUES(?,'group')",
                    (f"chat_type:{created.lastrowid}",),
                )
                return created.lastrowid
            return conn.execute(
                "SELECT id FROM conversations WHERE chat_id=?", (chat_id,)
            ).fetchone()["id"]

    async def get_or_create_conversation(self, chat_id: str, *, pending_key="") -> int | None:
        """New conversations are created only for verified, directly addressed groups."""
        cid = await asyncio.to_thread(self._get_or_create_conversation, chat_id, pending_key)
        if cid is not None:
            self.runtime.chat_ids[cid] = chat_id
        return cid

    async def confirm_group_event(self, chat_id: str, *, pending_key="") -> tuple[int | None, bool]:
        """A group event can identify existing history, never undo an explicit block."""

        def read():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if value(conn, f"absent:{chat_id}") or (
                    pending_key and not value(conn, pending_key)
                ):
                    return None, False
                if value(conn, f"verify:{chat_id}"):
                    raise AdmissionPending
                row = conn.execute(CHAT_TYPES + " WHERE c.chat_id=?", (chat_id,)).fetchone()
                if row is None:
                    # A failed identity lookup for an earlier @ must not let a
                    # later message establish the admission boundary out of order.
                    if (
                        pending_key
                        and conn.execute(
                            """SELECT 1 FROM sys_cache i JOIN sys_cache current ON current.key=?
                        WHERE i.key GLOB 'inbox:*' AND i.rowid<current.rowid
                        AND json_extract(i.val,'$.message.chat_id')=?
                        AND json_extract(i.val,'$.app_id')=json_extract(current.val,'$.app_id')
                        AND json_extract(i.val,'$.tenant_key')=json_extract(current.val,'$.tenant_key')
                        LIMIT 1""",
                            (pending_key, chat_id),
                        ).fetchone()
                    ):
                        raise AdmissionPending
                    return None, True
                cid = row["id"]
                if row["chat_type"] is None:
                    conn.execute(
                        "INSERT OR IGNORE INTO sys_cache(key,val) VALUES(?,'group')",
                        (f"chat_type:{cid}",),
                    )
                    return cid, active_group(conn, cid, chat_id)
                return cid, row["chat_type"] == "group"

        cid, allowed = await asyncio.to_thread(read)
        if cid is not None and allowed:
            self.runtime.chat_ids[cid] = chat_id
        return cid, allowed

    async def is_active_group(self, cid: int, chat_id: str | None = None) -> bool:
        def read():
            with self.db.connect() as conn:
                return _group_chat_id(conn, cid)

        actual = await asyncio.to_thread(read)
        if actual is None or (chat_id is not None and actual != chat_id):
            return False
        self.runtime.chat_ids[cid] = actual
        return True

    async def set_group_enabled(self, cid: int, enabled: bool) -> bool:
        def write():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if (
                    enabled
                    and conn.execute(
                        """SELECT 1 FROM conversations WHERE id=? AND EXISTS
                        (SELECT 1 FROM sys_cache WHERE key IN ('absent:' || chat_id,'verify:' || chat_id))""",
                        (cid,),
                    ).fetchone()
                ):
                    return False
                changed = bool(
                    conn.execute(
                        """UPDATE sys_cache SET val=? WHERE key=? AND val IN ('group','disabled')
                    AND EXISTS (SELECT 1 FROM conversations WHERE id=?)""",
                        ("group" if enabled else "disabled", f"chat_type:{cid}", cid),
                    ).rowcount
                )

                if changed and not enabled:
                    stop_group(conn, cid)
                return changed

        known = await asyncio.to_thread(write)
        if known and not enabled:
            self.runtime.advance_dialogue(cid)
        return known

    def _find_conversation(self, chat_id: str) -> int | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT id FROM conversations WHERE chat_id=?", (chat_id,)
            ).fetchone()
            return row["id"] if row else None

    async def find_conversation(self, chat_id: str) -> int | None:
        return await asyncio.to_thread(self._find_conversation, chat_id)

    def _load_conversation_context(self, conversation_id: int) -> tuple[list[dict], dict]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            if row is None:
                raise ValueError("conversation not found")
            messages = conn.execute(
                f"""
                SELECT m.* FROM messages m
                WHERE m.conversation_id=? AND m.id>? AND {CONTEXT} ORDER BY m.id
            """,
                (conversation_id, row["summary_until_id"]),
            ).fetchall()
            from dafeiyu.repositories.feishu_records import with_links

            messages = [with_links(conn, m) for m in messages]
        history = [
            {
                **dict(m),
                "mentions": json.loads(m["mentions_json"]),
                "is_observer": bool(m["is_observer"]),
            }
            for m in messages
        ]
        return history, self.state_domain.normalize_state(dict(row))

    async def load_conversation_context(self, conversation_id: int) -> tuple[list[dict], dict]:
        return await asyncio.to_thread(self._load_conversation_context, conversation_id)

    def _load_conversation_state(self, conversation_id: int) -> dict:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
        if row is None:
            raise ValueError("conversation not found")
        return self.state_domain.normalize_state(dict(row))

    async def load_conversation_state(self, conversation_id: int) -> dict:
        return await asyncio.to_thread(self._load_conversation_state, conversation_id)

    def _update_conversation_state(self, conversation_id: int, state: dict) -> None:
        state = self.state_domain.normalize_state(state)
        assignments = ",".join(f"{key}=?" for key in state)
        with self.db.connect() as conn:
            conn.execute(
                f"UPDATE conversations SET {assignments} WHERE id=?",
                (*state.values(), conversation_id),
            )

    async def update_conversation_state(self, conversation_id: int, state: dict) -> None:
        await asyncio.to_thread(self._update_conversation_state, conversation_id, state)

    async def mutate_state(self, conversation_id: int, mutator: Callable[[dict], dict]) -> dict:
        async with self.runtime.state_lock(conversation_id):
            state = self.state_domain.normalize_state(
                mutator(await self.load_conversation_state(conversation_id))
            )
            await self.update_conversation_state(conversation_id, state)
            return state

    def _get_gm_conversations(self) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute("""
                SELECT c.*, CASE WHEN t.val='group' AND EXISTS(
    SELECT 1 FROM sys_cache WHERE key IN ('absent:' || c.chat_id,'verify:' || c.chat_id)) THEN 'absent' ELSE t.val END AS chat_type, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) AS message_count,
                (SELECT COUNT(*) FROM memories m WHERE m.conversation_id=c.id) AS memory_count,
                (SELECT MAX(ts) FROM messages m WHERE m.conversation_id=c.id) AS last_message_ts
                FROM conversations c LEFT JOIN sys_cache t ON t.key='chat_type:' || c.id
                ORDER BY COALESCE((SELECT MAX(ts) FROM messages m WHERE m.conversation_id=c.id),c.created_at) DESC,c.id
            """).fetchall()
        return [
            {
                "id": r["id"],
                "chat_id": r["chat_id"],
                "group_enabled": r["chat_type"] == "group",
                "title": r["title"],
                "created_at": r["created_at"],
                "message_count": r["message_count"],
                "memory_count": r["memory_count"],
                "last_message_ts": r["last_message_ts"],
                "summary_until_id": r["summary_until_id"],
                "state": self.state_domain.normalize_state(dict(r)),
            }
            for r in rows
        ]

    async def get_gm_conversations(self) -> list[dict]:
        return await asyncio.to_thread(self._get_gm_conversations)

    async def rename(self, conversation_id: int, title: str) -> None:
        def write():
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE conversations SET title=? WHERE id=?",
                    (title, conversation_id),
                )

        await asyncio.to_thread(write)

    async def tick_targets(self) -> list[dict]:
        def read():
            with self.db.connect() as conn:
                targets = []
                for row in conn.execute(CHAT_TYPES + " ORDER BY c.id"):
                    if row["chat_type"] == "group":
                        targets.append({"id": row["id"], "chat_id": row["chat_id"]})
                    elif row["chat_type"] not in ("disabled", "p2p", "absent"):
                        log.warning("skipping unknown chat type conversation=%d", row["id"])
                return targets

        targets = await asyncio.to_thread(read)
        self.runtime.chat_ids.update((row["id"], row["chat_id"]) for row in targets)
        return targets

    async def resolve_conversation(
        self, conversation_id: int | None
    ) -> tuple[dict | None, list[dict]]:
        if conversation_id is None:
            return None, await self.get_gm_conversations()

        def read():
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT id,chat_id,title FROM conversations WHERE id=?",
                    (conversation_id,),
                ).fetchone()
            return dict(row) if row else None

        return await asyncio.to_thread(read), []

    async def evaluation_status(self, conversation_id: int) -> dict:
        def read():
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT * FROM proactive_evaluations WHERE conversation_id=?",
                    (conversation_id,),
                ).fetchone()
                return dict(row) if row else {"until_id": 0, "last_attempt": 0}

        return await asyncio.to_thread(read)

    async def record_evaluation(self, conversation_id: int, until_id: int | None, now: float):
        def write():
            with self.db.connect() as conn:
                conn.execute(
                    "INSERT INTO proactive_evaluations(conversation_id,until_id,last_attempt) VALUES(?,?,?) "
                    "ON CONFLICT(conversation_id) DO UPDATE SET until_id=MAX(until_id,excluded.until_id),last_attempt=excluded.last_attempt",
                    (conversation_id, until_id or 0, now),
                )

        await asyncio.to_thread(write)
