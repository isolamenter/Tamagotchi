"""One idempotent set of changes per source message, folded in event order."""

import json

from dafeiyu.domain.address import Address, validate_changes
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.sqlite import run_io
from dafeiyu.repositories.visibility import ORIGINAL, revision, value


async def save_changes(db, cid, items, changes, expected):
    groups = validate_changes(changes, items)

    def write():
        with db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if revision(conn, cid) != expected:
                raise DeliveryRejected("address source changed")
            for i, ops in groups.items():
                item = items[i]
                link = json.loads(value(conn, f"link:{cid}:{item.message_id}", "{}"))
                row = conn.execute(
                    f"""SELECT id,evidence_text FROM messages WHERE conversation_id=?
                    AND id=? AND sender_open_id=? AND source_message_id=? AND role='user'
                    AND source='direct' AND content_kind IN ('text','post') AND {ORIGINAL}""",
                    (cid, link.get("id"), item.sender_open_id, item.message_id),
                ).fetchone()
                if not row or not all(q in (row["evidence_text"] or "") for _, _, q in ops):
                    raise ValueError("address source not available")
                key = f"address:{cid}:{row['id']}"
                data = json.dumps([(op, name) for op, name, _ in ops], ensure_ascii=False)
                conn.execute("INSERT OR IGNORE INTO sys_cache(key,val) VALUES(?,?)", (key, data))
                if value(conn, key) != data:
                    raise ValueError("different changes on replay")

    await run_io(write)


async def addresses(db, cid):
    def read():
        states = {}
        with db.connect() as conn:
            rows = conn.execute(
                f"""SELECT sender_open_id,sender_name,c.val
                FROM sys_cache c JOIN messages m ON m.id=CAST(substr(c.key,?) AS INTEGER)
                WHERE c.key GLOB ? AND m.conversation_id=? AND {ORIGINAL}
                ORDER BY m.ts,m.id""",
                (len(f"address:{cid}:") + 1, f"address:{cid}:*", cid),
            )
            for oid, display, data in rows:
                state = states.setdefault(oid, Address())
                for op, name in json.loads(data):
                    state.apply(op, name, display)
        return states

    return await run_io(read)
