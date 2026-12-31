from __future__ import annotations

import asyncio
import json
import logging
import time

from dafeiyu.config import AppConfig
from dafeiyu.domain.memory import MemoryDomain
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.sqlite import Database, run_io
from dafeiyu.repositories.visibility import (
    CONTEXT,
    MEMORY_VISIBLE,
    ORIGINAL,
    PUBLIC,
    revision,
    visible,
)

log = logging.getLogger("dafeiyu")


class MemoryRepository:
    def __init__(self, db: Database, memory_domain: MemoryDomain, config: AppConfig):
        self.db = db
        self.memory_domain = memory_domain
        self.config = config

    @staticmethod
    def _attribution(row):
        return {
            **{k: json.loads(row[k]) for k in ("subject_ids", "reporter_ids", "evidence")},
            **{
                k: row[k]
                for k in (
                    "origin",
                    "profile_key",
                    "profile_category",
                    "confidence",
                    "expires_at",
                    "superseded_by",
                )
            },
        }

    async def subject_cards(
        self, cid: int, subjects: set[str], limit: int = 8, profiles_only=False, *, now=None
    ) -> list[dict]:
        if not subjects:
            return []

        def read():
            with self.db.connect() as conn:
                rows = conn.execute(
                    "SELECT DISTINCT m.* FROM memories m, json_each(m.subject_ids) s "
                    "WHERE m.conversation_id=? AND NOT EXISTS (SELECT 1 FROM sys_cache WHERE key='paused:' || m.id) AND s.value IN ("
                    + ",".join("?" for _ in subjects)
                    + ") "
                    "AND m.superseded_by IS NULL AND (m.expires_at IS NULL OR m.expires_at>COALESCE(?,unixepoch())) "
                    + (" AND m.profile_key!=''" if profiles_only else "")
                    + " ORDER BY m.id DESC LIMIT ?",
                    (cid, *sorted(subjects), now, limit),
                ).fetchall()
            return [{**dict(r), **self._attribution(r), "when": r["when_text"]} for r in rows]

        return await asyncio.to_thread(read)

    async def short_evidence(self, cid, cards, expected_revision, subjects: set[str]):
        """Only use the exact validated excerpt, never expand a summary to its whole batch."""

        def read():
            result = {}
            with self.db.connect() as conn:
                conn.execute("BEGIN")
                if expected_revision is not None and expected_revision != revision(conn, cid):
                    return {}
                for card in cards:
                    targets = subjects.intersection(card["subject_ids"])
                    if not targets:
                        continue
                    for ref in reversed(card.get("evidence", [])):
                        quote = ref.get("quote")
                        if (
                            ref.get("legacy_unverified")
                            or ref.get("relation") not in ("self", "mention")
                            or not isinstance(quote, str)
                            or not quote.strip()
                            or len(quote) > 240
                        ):
                            continue
                        row = conn.execute(
                            f"""SELECT sender_open_id,evidence_text,mentions_json FROM messages
                            WHERE conversation_id=? AND id=? AND role='user' AND {ORIGINAL} AND {PUBLIC}
                            AND source IN ('direct','observer','imported') AND content_kind IN ('text','post')""",
                            (cid, ref.get("message_id")),
                        ).fetchone()
                        if not row:
                            continue
                        linked = (
                            {row["sender_open_id"]}
                            if ref["relation"] == "self"
                            else {m.get("open_id") for m in json.loads(row["mentions_json"])}
                        )
                        if (
                            targets.intersection(linked)
                            and row["sender_open_id"]
                            and row["sender_open_id"] == ref.get("reporter_id")
                            and quote in (row["evidence_text"] or "")
                        ):
                            result[card["id"]] = (row["sender_open_id"], quote)
                            break
            return result

        return await run_io(read)

    async def store_embeddings(self, rows: list[tuple[int, str, list[float]]]) -> None:
        def write():
            with self.db.connect() as conn:
                conn.executemany(
                    "INSERT INTO memory_embeddings(memory_id,provider,model,dimension,content,vec,updated_at) "
                    f"SELECT id,?,?,?,?,?,? FROM memories WHERE id=? AND {MEMORY_VISIBLE} AND superseded_by IS NULL "
                    "AND (expires_at IS NULL OR expires_at > unixepoch()) "
                    "ON CONFLICT(memory_id) DO UPDATE SET "
                    "provider=excluded.provider,model=excluded.model,dimension=excluded.dimension,"
                    "content=excluded.content,vec=excluded.vec,updated_at=excluded.updated_at",
                    [
                        (
                            self.config.llm_provider,
                            self.config.embed_model,
                            len(vec),
                            content,
                            self.memory_domain.vec_pack(vec),
                            time.time(),
                            mid,
                        )
                        for mid, content, vec in rows
                    ],
                )

        await run_io(write)

    async def store_embedding(self, memory_id: int, content: str, vec: list[float]) -> None:
        await self.store_embeddings([(memory_id, content, vec)])

    async def prune_inactive_embeddings(self, conversation_id: int) -> int:
        """Delete derived embeddings for superseded or expired memories (keeps audit rows)."""

        def write() -> int:
            with self.db.connect() as conn:
                cur = conn.execute(
                    "DELETE FROM memory_embeddings WHERE memory_id IN ("
                    "SELECT id FROM memories WHERE conversation_id=? AND ("
                    "superseded_by IS NOT NULL OR (expires_at IS NOT NULL AND expires_at <= unixepoch())"
                    "))",
                    (conversation_id,),
                )
                return cur.rowcount

        return await asyncio.to_thread(write)

    async def embedding_status(self) -> dict:
        def read():
            with self.db.connect() as conn:
                total, ready = conn.execute(
                    "SELECT COUNT(*), COUNT(e.memory_id) FROM memories m "
                    "LEFT JOIN memory_embeddings e ON e.memory_id=m.id AND e.provider=? AND e.model=? "
                    f"WHERE {MEMORY_VISIBLE} AND m.superseded_by IS NULL AND (m.expires_at IS NULL OR m.expires_at > unixepoch())",
                    (self.config.llm_provider, self.config.embed_model),
                ).fetchone()
            return {"total": total, "ready": ready, "pending": total - ready}

        return await asyncio.to_thread(read)

    @staticmethod
    def _freshness(now: float, ts: float, expires: float | None) -> float:
        lifetime = max(1, expires - ts) if expires else 30 * 86400
        return 1 - 0.2 * min(1, max(0, now - ts) / lifetime)

    def _score_cards(
        self,
        conversation_id: int,
        q_vec: list[float],
        k: int,
        subject_ids=None,
        only_subjects=False,
    ) -> list[dict]:
        subjects = sorted(subject_ids or ())
        subject_filter = ""
        params = []
        if subject_ids is not None or only_subjects:
            match = (
                "EXISTS(SELECT 1 FROM json_each(c.subject_ids) s WHERE s.value IN ("
                + ",".join("?" for _ in subjects)
                + "))"
                if subjects
                else "0"
            )
            subject_filter = " AND " + (
                match if only_subjects else "(c.subject_ids='[]' OR " + match + ")"
            )
            params = subjects
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT e.memory_id, e.vec, c.* "
                "FROM memory_embeddings e JOIN memories c ON c.id = e.memory_id "
                f"WHERE c.conversation_id = ? AND {MEMORY_VISIBLE} AND c.superseded_by IS NULL AND (c.expires_at IS NULL OR c.expires_at > unixepoch()) AND e.provider = ? AND e.model = ? AND e.dimension = ? "
                + subject_filter
                + " ORDER BY e.memory_id DESC LIMIT ?",
                (
                    conversation_id,
                    self.config.llm_provider,
                    self.config.embed_model,
                    len(q_vec),
                    *params,
                    self.config.recall_scan_max,
                ),
            ).fetchall()
        if not rows:
            return []
        now = time.time()
        scored = []
        for row in rows:
            vec = self.memory_domain.vec_unpack(row["vec"])
            sim = self.memory_domain.cosine(q_vec, vec)
            if sim <= 0 or sim < self.config.recall_min_similarity:
                continue
            weight = 1.0
            if row["profile_category"] == "current_event" or row["expires_at"] is not None:
                evidence = json.loads(row["evidence"])
                ts = max(
                    (e["ts"] for e in evidence if isinstance(e, dict) and e.get("ts")),
                    default=row["created_at"],
                )
                weight = self._freshness(now, ts, row["expires_at"])
            scored.append((sim * weight, sim, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        out = []
        for _, sim, row in scored[:k]:
            out.append(
                {
                    **self._attribution(row),
                    "id": row["memory_id"],
                    "score": sim,
                    "kind": row["kind"],
                    "when": row["when_text"],
                    "who": row["who"],
                    "what": row["what"],
                    "vibe": row["vibe"],
                    "created_at": row["created_at"],
                }
            )
        return out

    async def score_cards(
        self,
        conversation_id: int,
        q_vec: list[float],
        k: int,
        subject_ids=None,
        only_subjects=False,
    ) -> list[dict]:
        return await asyncio.to_thread(
            self._score_cards, conversation_id, q_vec, k, subject_ids, only_subjects
        )

    def _recent_cards(self, conversation_id: int, n: int) -> list[dict]:
        if n <= 0:
            return []
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories "
                f"WHERE conversation_id = ? AND {MEMORY_VISIBLE} AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at > unixepoch()) ORDER BY id DESC LIMIT ?",
                (conversation_id, n),
            ).fetchall()
        return [
            {
                **self._attribution(row),
                "id": row["id"],
                "kind": row["kind"] if "kind" in row.keys() else "reality",
                "when": row["when_text"],
                "who": row["who"],
                "what": row["what"],
                "vibe": row["vibe"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    async def recent_cards(self, conversation_id: int, n: int) -> list[dict]:
        return await asyncio.to_thread(self._recent_cards, conversation_id, n)

    def _list_cards(
        self, conversation_id: int, limit: int, before_id: int | None = None
    ) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * "
                "FROM memories WHERE conversation_id = ? AND (? IS NULL OR id < ?) ORDER BY id DESC LIMIT ?",
                (conversation_id, before_id, before_id, limit),
            ).fetchall()
        return [
            {
                **self._attribution(row),
                "id": row["id"],
                "kind": row["kind"] if "kind" in row.keys() else "reality",
                "when": row["when_text"],
                "who": row["who"],
                "what": row["what"],
                "vibe": row["vibe"],
                "hooks": row["hooks"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    async def list_cards(
        self, conversation_id: int, limit: int, before_id: int | None = None
    ) -> list[dict]:
        return await asyncio.to_thread(self._list_cards, conversation_id, limit, before_id)

    async def current_revision(self, cid):
        def read():
            with self.db.connect() as conn:
                return revision(conn, cid)

        return await run_io(read)

    async def group_active(self, cid, expected_revision=None):
        def check():
            with self.db.connect() as conn:
                return active_group(conn, cid) and (
                    expected_revision is None or revision(conn, cid) == expected_revision
                )

        return await asyncio.to_thread(check)

    async def embedding_allowed(self, ids):
        def check():
            with self.db.connect() as conn:
                marks = ",".join("?" for _ in ids)
                rows = conn.execute(
                    f"SELECT conversation_id FROM memories WHERE id IN ({marks}) AND {MEMORY_VISIBLE}",
                    ids,
                ).fetchall()
                return (
                    len(rows) == len(ids)
                    and len({r[0] for r in rows}) == 1
                    and active_group(conn, rows[0][0])
                )

        return await run_io(check)

    def _get_compress_context(self, conversation_id: int) -> tuple[int, int, float, list[dict]]:
        with self.db.connect() as conn:
            conversation_row = conn.execute(
                "SELECT summary_until_id, compress_fail_count, last_compress_attempt "
                "FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if not conversation_row:
                return 0, 0, 0.0, []
            summary_until_id = conversation_row["summary_until_id"]
            compress_fail_count = conversation_row["compress_fail_count"]
            last_compress_attempt = conversation_row["last_compress_attempt"]
            rows = conn.execute(
                "SELECT m.*, p.val AS parent FROM messages m "
                "LEFT JOIN sys_cache p ON p.key='parent:' || m.conversation_id || ':' || m.id "
                f"WHERE m.conversation_id = ? AND {CONTEXT} AND m.id > ? ORDER BY m.id LIMIT ?",
                (
                    conversation_id,
                    summary_until_id,
                    self.config.buffer_keep + self.config.consolidation["max_messages"],
                ),
            ).fetchall()
        return (
            summary_until_id,
            compress_fail_count,
            last_compress_attempt,
            [
                {
                    **dict(row),
                    "parent": json.loads(row["parent"] or "{}"),
                    "content": row["evidence_text"]
                    if row["role"] == "user" and row["evidence_text"] is not None
                    else row["content"],
                }
                for row in rows
            ],
        )

    async def get_compress_context(
        self, conversation_id: int
    ) -> tuple[int, int, float, list[dict]]:
        return await asyncio.to_thread(self._get_compress_context, conversation_id)

    def _save_compressed_cards(
        self,
        conversation_id: int,
        cards_raw: list[dict],
        new_until_id: int,
        *,
        allow_empty: bool = False,
        expected_revision: int | None = None,
    ) -> list[tuple[int, dict]]:
        inserted = []
        now = time.time()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if expected_revision is not None and expected_revision != revision(
                conn, conversation_id
            ):
                raise ValueError("compression sources changed")
            if not active_group(conn, conversation_id) or any(
                not visible(conn, conversation_id, e["message_id"])
                for card in cards_raw
                if isinstance(card, dict)
                for e in card.get("evidence", [])
                if e.get("message_id")
            ):
                raise ValueError("stale compression")
            for card in cards_raw:
                if not isinstance(card, dict):
                    continue
                what = (card.get("what") or "").strip()
                if not what:
                    continue
                kind = (card.get("kind") or "reality").strip()
                if kind not in {"reality", "hearsay", "imagination"}:
                    raise ValueError("invalid memory kind")
                row = conn.execute(
                    "INSERT INTO memories "
                    "(conversation_id, kind, when_text, who, what, vibe, hooks, created_at, source_until_id, subject_ids, reporter_ids, evidence, origin) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'compression') RETURNING id",
                    (
                        conversation_id,
                        kind,
                        (card.get("when") or "").strip(),
                        (card.get("who") or "").strip(),
                        what,
                        (card.get("vibe") or "").strip(),
                        (card.get("hooks") or "").strip(),
                        now,
                        new_until_id,
                        json.dumps(card.get("subject_ids", [])),
                        json.dumps(card.get("reporter_ids", [])),
                        json.dumps(card.get("evidence", []), ensure_ascii=False),
                    ),
                ).fetchone()
                inserted.append((row["id"], card))
            # The service may explicitly acknowledge a valid "nothing to remember"
            # response. Never infer that from a nonempty batch filtered to zero cards.
            # This only moves the prompt checkpoint; raw messages remain in SQLite.
            if inserted or (allow_empty and not cards_raw):
                conn.execute(
                    "UPDATE conversations SET summary_until_id = ?, compress_fail_count = 0, "
                    "last_compress_attempt = ? WHERE id = ?",
                    (new_until_id, now, conversation_id),
                )
        return inserted

    async def save_compressed_cards(
        self,
        conversation_id: int,
        cards_raw: list[dict],
        new_until_id: int,
        *,
        allow_empty: bool = False,
        expected_revision: int | None = None,
    ) -> list[tuple[int, dict]]:
        return await asyncio.to_thread(
            self._save_compressed_cards,
            conversation_id,
            cards_raw,
            new_until_id,
            allow_empty=allow_empty,
            expected_revision=expected_revision,
        )

    def _handle_compress_failure(
        self, conversation_id: int, current_fail_count: int, new_until_id: int
    ) -> int:
        now = time.time()
        next_fail_count = current_fail_count + 1
        with self.db.connect() as conn:
            # A failure must never advance summary_until_id: doing so removes
            # raw history without a durable memory card.
            conn.execute(
                "UPDATE conversations SET compress_fail_count = ?, last_compress_attempt = ? "
                "WHERE id = ?",
                (next_fail_count, now, conversation_id),
            )
        return next_fail_count

    async def handle_compress_failure(
        self, conversation_id: int, current_fail_count: int, new_until_id: int
    ) -> int:
        return await asyncio.to_thread(
            self._handle_compress_failure,
            conversation_id,
            current_fail_count,
            new_until_id,
        )
