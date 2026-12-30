from __future__ import annotations

import asyncio
import json
import time
import uuid

from dafeiyu.repositories.feishu_records import FeishuRecords, inbox_key, record_links, with_links
from dafeiyu.repositories.visibility import CONTEXT, put, recalled, revision, value

CARD_LINK_WINDOW_SEC = 60


class MessageRepository(FeishuRecords):
    def _append_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        sender_name: str = "",
        is_observer: bool = False,
        sender_open_id: str = "",
        source: str = "direct",
        reply_mode: str = "",
        source_message_id: str = "",
        mentions: tuple[dict, ...] = (),
        ts: float | None = None,
        content_kind: str = "text",
        evidence_text: str | None = None,
        parent_id: str = "",
        root_id: str = "",
        thread_id: str = "",
        file_key: str = "",
        refs: tuple[int | str, ...] = (),
        transient_media: bool = False,
        media_source_id: str = "",
        expected_revision: int | None = None,
    ) -> int:
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if source_message_id and role == "user":
                chat = conn.execute(
                    "SELECT chat_id FROM conversations WHERE id=?", (conversation_id,)
                ).fetchone()[0]
                if (
                    recalled(conn, chat, source_message_id)
                    or recalled(conn, chat, media_source_id)
                    or (
                        expected_revision is not None
                        and expected_revision != revision(conn, conversation_id)
                    )
                ):
                    return 0
                existing = value(conn, f"link:{conversation_id}:{source_message_id}")
                if existing:
                    return json.loads(existing)["id"]
            cur = conn.execute(
                "INSERT INTO messages "
                "(conversation_id, role, content, ts, sender_name, sender_open_id, is_observer, source, reply_mode, source_message_id, mentions_json, content_kind, evidence_text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    conversation_id,
                    role,
                    content,
                    time.time() if ts is None else ts,
                    sender_name,
                    sender_open_id,
                    1 if is_observer else 0,
                    source,
                    reply_mode,
                    source_message_id,
                    json.dumps(mentions, ensure_ascii=False),
                    content_kind,
                    content if evidence_text is None and content_kind == "text" else evidence_text,
                ),
            )
            if source_message_id and role == "assistant":
                chat = conn.execute(
                    "SELECT chat_id FROM conversations WHERE id=?", (conversation_id,)
                ).fetchone()[0]
                if recalled(conn, chat, source_message_id) or recalled(conn, chat, parent_id):
                    conn.execute(
                        "INSERT OR IGNORE INTO sys_cache(key,val) VALUES(?,'1')",
                        (f"hidden:{cur.lastrowid}",),
                    )
            if refs:
                put(
                    conn,
                    f"published_refs:{conversation_id}:{cur.lastrowid}",
                    list(dict.fromkeys(refs)),
                )
            if transient_media:
                put(conn, f"transient:{cur.lastrowid}", 1)
            self._link_parent(conn, conversation_id, cur.lastrowid, parent_id)
            record_links(
                conn,
                conversation_id,
                cur.lastrowid,
                source_message_id,
                parent_id,
                root_id,
                thread_id,
                file_key,
            )
            return int(cur.lastrowid)

    async def append_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        sender_name: str = "",
        is_observer: bool = False,
        sender_open_id: str = "",
        source: str = "direct",
        reply_mode: str = "",
        source_message_id: str = "",
        mentions: tuple[dict, ...] = (),
        ts: float | None = None,
        content_kind: str = "text",
        evidence_text: str | None = None,
        parent_id: str = "",
        root_id: str = "",
        thread_id: str = "",
        file_key: str = "",
        refs: tuple[int | str, ...] = (),
        transient_media: bool = False,
        media_source_id: str = "",
        expected_revision: int | None = None,
    ) -> int:
        return await asyncio.to_thread(
            self._append_message,
            conversation_id,
            role,
            content,
            sender_name,
            is_observer,
            sender_open_id,
            source,
            reply_mode,
            source_message_id,
            mentions,
            ts,
            content_kind,
            evidence_text,
            parent_id,
            root_id,
            thread_id,
            file_key,
            refs,
            transient_media,
            media_source_id,
            expected_revision,
        )

    @staticmethod
    def _link_parent(conn, cid, mid, parent_id):
        if not parent_id:
            return
        # Resolve within the same group. Persist local links, including dream continuations.
        row = conn.execute(
            """SELECT m.id, m.source, p.val FROM messages m
               LEFT JOIN sys_cache p ON p.key='parent:' || m.conversation_id || ':' || m.id
               WHERE m.conversation_id=? AND m.source_message_id=? AND m.id<?
               ORDER BY m.id DESC LIMIT 1""",
            (cid, parent_id, mid),
        ).fetchone()
        if row:
            dream = row["source"] == "dream" or json.loads(row["val"] or "{}").get("dream", False)
            conn.execute(
                "INSERT INTO sys_cache(key,val) VALUES(?,?)",
                (
                    f"parent:{cid}:{mid}",
                    json.dumps(dict(id=row["id"], source=row["source"], dream=dream)),
                ),
            )

    def _append_observer_batch(self, conversation_id: int, items: list[dict]) -> None:
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            chat = conn.execute(
                "SELECT chat_id FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()[0]
            for item in items:
                platform_id = item.get("source_message_id", "")
                if item.get("accepted_revision", 0) < int(
                    value(conn, f"stopped:{conversation_id}", 0)
                ):
                    continue
                if platform_id:
                    conn.execute(
                        "DELETE FROM sys_cache WHERE key=?", (inbox_key(chat, platform_id),)
                    )
                    if recalled(conn, chat, platform_id) or value(
                        conn, f"link:{conversation_id}:{platform_id}"
                    ):
                        continue
                cur = conn.execute(
                    """INSERT INTO messages
                    (conversation_id, role, content, ts, sender_name, sender_open_id, is_observer,
                     source, source_message_id, mentions_json, content_kind, evidence_text)
                    VALUES (?, 'user', ?, ?, ?, ?, 1, 'observer', ?, ?, ?, ?)""",
                    (
                        conversation_id,
                        item["content"],
                        item["ts"],
                        item["sender_name"],
                        item.get("open_id", ""),
                        item.get("source_message_id", ""),
                        json.dumps(item.get("mentions", []), ensure_ascii=False),
                        item.get("content_kind", "text"),
                        item.get("evidence_text", item["content"]),
                    ),
                )
                self._link_parent(conn, conversation_id, cur.lastrowid, item.get("parent_id"))
                record_links(
                    conn,
                    conversation_id,
                    cur.lastrowid,
                    platform_id,
                    item.get("parent_id", ""),
                    item.get("root_id", ""),
                    item.get("thread_id", ""),
                    item.get("file_key", ""),
                )

    async def append_observer_batch(self, conversation_id: int, items: list[dict]) -> None:
        await asyncio.to_thread(self._append_observer_batch, conversation_id, items)

    def _recent_messages(
        self, conversation_id: int, limit: int, before_id: int | None = None
    ) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM messages WHERE conversation_id = ? AND {CONTEXT} AND (? IS NULL OR id < ?) ORDER BY id DESC LIMIT ?",
                (conversation_id, before_id, before_id, limit),
            ).fetchall()
            rows = [with_links(conn, r) for r in rows]
        items = [
            {
                **dict(row),
                "mentions": json.loads(row["mentions_json"]),
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "ts": row["ts"],
                "is_observer": bool(row["is_observer"]),
                "sender_name": row["sender_name"] or "",
                "source": row["source"],
                "reply_mode": row["reply_mode"],
                "meme_tag": row["meme_tag"],
            }
            for row in rows
        ]
        items.reverse()
        return items

    async def recent_messages(
        self, conversation_id: int, limit: int, before_id: int | None = None
    ) -> list[dict]:
        return await asyncio.to_thread(self._recent_messages, conversation_id, limit, before_id)

    def _find_by_source_message_id(
        self, conversation_id: int, source_message_id: str
    ) -> dict | None:
        if not source_message_id:
            return None
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * "
                f"FROM messages WHERE conversation_id = ? AND source_message_id = ? AND {CONTEXT} "
                "ORDER BY id DESC LIMIT 1",
                (conversation_id, source_message_id),
            ).fetchone()
            return with_links(conn, row) if row else None

    async def find_by_source_message_id(
        self, conversation_id: int, source_message_id: str
    ) -> dict | None:
        return await asyncio.to_thread(
            self._find_by_source_message_id, conversation_id, source_message_id
        )

    def _recent_assistant_messages(
        self,
        conversation_id: int,
        *,
        sources: tuple[str, ...],
        since_ts: float = 0.0,
        limit: int = 20,
    ) -> list[dict]:
        if not sources or limit <= 0:
            return []
        placeholders = ",".join("?" for _ in sources)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT id, content, ts, source FROM messages "
                f"WHERE conversation_id = ? AND {CONTEXT} AND role = 'assistant' "
                f"AND source IN ({placeholders}) AND ts > ? "
                f"ORDER BY id DESC LIMIT ?",
                (conversation_id, *sources, since_ts, limit),
            ).fetchall()
        items = [dict(row) for row in rows]
        items.reverse()
        return items

    async def recent_assistant_messages(
        self,
        conversation_id: int,
        *,
        sources: tuple[str, ...] = ("direct", "proactive"),
        since_ts: float = 0.0,
        limit: int = 20,
    ) -> list[dict]:
        return await asyncio.to_thread(
            self._recent_assistant_messages,
            conversation_id,
            sources=sources,
            since_ts=since_ts,
            limit=limit,
        )

    def _count_unsummarized(self, conversation_id: int) -> int:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM messages "
                f"WHERE conversation_id = ? AND {CONTEXT} "
                "AND id > (SELECT summary_until_id FROM conversations WHERE id = ?)",
                (conversation_id, conversation_id),
            ).fetchone()
        return row["c"]

    async def count_unsummarized(self, conversation_id: int) -> int:
        return await asyncio.to_thread(self._count_unsummarized, conversation_id)

    def _set_meme_tag(self, message_id: int, tag: str) -> None:
        with self.db.connect() as conn:
            conn.execute("UPDATE messages SET meme_tag=? WHERE id=?", (tag, message_id))

    async def set_meme_tag(self, message_id: int, tag: str) -> None:
        await asyncio.to_thread(self._set_meme_tag, message_id, tag)

    async def record_published_card(
        self, conversation_id: int, message_id: str, text: str, image_key: str
    ) -> None:
        def write():
            with self.db.connect() as conn:
                conn.execute(
                    "INSERT INTO published_cards(card_id,conversation_id,message_id,content,image_key,created_at) "
                    "VALUES(?,?,?,?,?,?)",
                    (uuid.uuid4().hex, conversation_id, message_id, text, image_key, time.time()),
                )

        await asyncio.to_thread(write)

    def _published_journal(self, conversation_id: int, limit: int) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT id, source, content, ts FROM messages WHERE conversation_id=? "
                "AND role='assistant' AND source IN ('diary','dream') ORDER BY id DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
            cards = conn.execute(
                "SELECT card_id, content, image_key, created_at FROM published_cards "
                "WHERE conversation_id=? ORDER BY created_at",
                (conversation_id,),
            ).fetchall()
        # DeliveryService writes the card row, then the message row, for one successful send;
        # a card links only to the message with identical text recorded right after it.
        unmatched = [dict(card) for card in cards]
        entries = []
        for row in reversed(rows):
            card = next(
                (
                    c
                    for c in reversed(unmatched)
                    if c["content"] == row["content"]
                    and 0 <= row["ts"] - c["created_at"] <= CARD_LINK_WINDOW_SEC
                ),
                None,
            )
            if card is not None:
                unmatched.remove(card)
            entries.append(
                {
                    "kind": row["source"],
                    "status": "sent",
                    "ts": row["ts"],
                    "text": row["content"],
                    "card": card,
                }
            )
        oldest = rows[-1]["ts"] if len(rows) == limit else float("-inf")
        # A recorded card is a confirmed send even if the message row is missing; its kind
        # (diary or dream) was never stored, so it stays unknown.
        entries += [
            {"kind": "", "status": "sent", "ts": c["created_at"], "text": c["content"], "card": c}
            for c in unmatched
            if c["created_at"] >= oldest
        ]
        for entry in entries:
            if entry["card"] is not None:
                entry["card"] = {
                    "card_id": entry["card"]["card_id"],
                    "has_image": bool(entry["card"]["image_key"]),
                }
        entries.sort(key=lambda e: e["ts"], reverse=True)
        return entries

    async def published_journal(self, conversation_id: int, limit: int) -> list[dict]:
        return await asyncio.to_thread(self._published_journal, conversation_id, limit)

    def _card_image_key(self, conversation_id: int, card_id: str) -> str:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT image_key FROM published_cards WHERE conversation_id=? AND card_id=?",
                (conversation_id, card_id),
            ).fetchone()
        return row["image_key"] if row else ""

    async def card_image_key(self, conversation_id: int, card_id: str) -> str:
        return await asyncio.to_thread(self._card_image_key, conversation_id, card_id)
