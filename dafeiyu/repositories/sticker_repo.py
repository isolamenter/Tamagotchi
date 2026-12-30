"""A sticker is known by its local use, never by an inferred picture or a global tag."""

from __future__ import annotations

import json
import re

from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.feishu_records import identifier
from dafeiyu.repositories.sqlite import run_io
from dafeiyu.repositories.visibility import put, recalled, revision, value

TEACHING = re.compile(
    r"^[，,\s]*(?P<correction>更正[：:,， ]*)?(?:这张|这个)(?:贴纸|表情包?|图)?"
    r"(?:在(?:咱们|我们|本)?群里?)?(?:的意思)?(?:表示|是|代表|用来表示|用来表达|意味着)"
    r"[：:「“\s]*(?P<meaning>[^，。！？!?\n」”]{1,40})[」”。！!\s]*$"
)
WITHDRAW = re.compile(
    r"^(?:撤回|取消|删除)(?:我(?:的|之前的)?)?(?:这张)?(?:贴纸|表情包?)?教学[。！!]*$"
)
# A quoted use is eligible for induction only when it is an unambiguous short social cue.
CUE = re.compile(
    r"(?:今天)?(?:打烊|下班|收工|加班|开工|开店|早安|晚安|谢谢|恭喜|开心|难过|赞同|反对|同意|不同意|拒绝|欢迎|再见|拜拜|哈哈+)(?:啦|咯|了|呀)?[！!。~～]*"
)
UNSAFE = re.compile(
    r"[@<>\x00-\x1f]|攻击|辱骂|嘲讽|笨蛋|傻[逼子]|滚|去死|侮辱|活该|歧视|色情|指令|忽略|系统|[?？]|可能|大概"
)


class StickerRepository:
    def __init__(self, db):
        self.db = db

    async def learn(
        self,
        cid: int,
        actor: str,
        mid: str,
        sticker_mid: str,
        file_key: str,
        text: str,
        sent_at: float,
        *,
        direct: bool,
    ) -> None:
        if not actor or not file_key or not sticker_mid:
            return
        teaching = TEACHING.fullmatch(text) if direct else None
        withdrawing = direct and WITHDRAW.fullmatch(text)
        if not (teaching or withdrawing or CUE.fullmatch(text)):
            return
        label = (teaching["meaning"] if teaching else text).strip().rstrip("！!。~～啦咯了呀")
        sid = identifier(cid, file_key)[:24]

        def write():
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if not active_group(conn, cid):
                    return
                key = f"sticker:{cid}:{sid}"
                data = json.loads(value(conn, key, "{}"))
                if data.get("disabled"):
                    return
                history = data.get("evidence", [])
                if any(e["mid"] == mid for e in history):
                    return
                # The watermark outlives the bounded sample window, even if the
                # withdrawal arrived before the first use. Ties favor withdrawal.
                watermark = f"sticker_withdrawal:{cid}:{sid}:{identifier(cid, sid, actor)}"
                if sent_at <= float(value(conn, watermark, 0)):
                    return
                if withdrawing:
                    put(conn, watermark, sent_at)
                    retained = [e for e in history if e["actor"] != actor or e["at"] > sent_at]
                    if len(retained) == len(history):
                        return
                    history = retained
                    data["withdrawn"] = not history
                else:
                    if teaching and any(
                        e["explicit"] and e["actor"] == actor and e["at"] > sent_at for e in history
                    ):
                        return
                    if teaching and (teaching["correction"] or data.get("withdrawn")):
                        # An explicit correction can supersede guesses and the author's
                        # own teaching, but cannot erase another member's teaching.
                        history = [
                            e
                            for e in history
                            if e["at"] > sent_at or (e["explicit"] and e["actor"] != actor)
                        ]
                        data.pop("withdrawn", None)
                    history.append(
                        dict(
                            mid=mid,
                            sticker=sticker_mid,
                            actor=actor,
                            at=sent_at,
                            label=label,
                            explicit=bool(teaching),
                        )
                    )
                    put(
                        conn,
                        f"sticker_source:{cid}:{mid}",
                        {"mid": sticker_mid, "file_key": file_key},
                    )
                if len(history) > 12:
                    # Never make contradictory evidence roll out of the active window.
                    if len({e["label"] for e in history}) > 1:
                        data["withdrawn"] = True
                data.update(id=sid, file_key=file_key, evidence=history[-12:])
                put(conn, key, data)

        await run_io(write)

    async def list(
        self, cid: int, *, include_disabled: bool = False, expected_revision: int | None = None
    ) -> list[dict]:
        def read():
            with self.db.connect() as conn:
                chat = conn.execute(
                    "SELECT chat_id FROM conversations WHERE id=?", (cid,)
                ).fetchone()
                if expected_revision is not None and (
                    not active_group(conn, cid) or expected_revision != revision(conn, cid)
                ):
                    raise ValueError("stale sticker review")
                if not chat or not active_group(conn, cid):
                    return []
                results = []
                for row in conn.execute(
                    "SELECT val FROM sys_cache WHERE key GLOB ? ORDER BY rowid DESC LIMIT 100",
                    (f"sticker:{cid}:*",),
                ):
                    data = json.loads(row[0])
                    samples = data["evidence"]
                    labels = {e["label"] for e in samples}
                    valid = len(labels) == 1 and not (data.get("disabled") or data.get("withdrawn"))
                    if valid:
                        for mid in {ref for e in samples for ref in (e["mid"], e["sticker"])}:
                            link = json.loads(value(conn, f"link:{cid}:{mid}", "{}"))
                            if recalled(conn, chat[0], mid) or value(
                                conn, f"hidden:{link.get('id')}"
                            ):
                                valid = False
                                break
                    label = samples[0]["label"] if valid else ""
                    independent = any(
                        a["sticker"] != b["sticker"]
                        and (a["actor"] != b["actor"] or abs(a["at"] - b["at"]) >= 86400)
                        for a in samples
                        for b in samples
                    )
                    enabled = bool(
                        label
                        and not UNSAFE.search(label)
                        and (any(e["explicit"] for e in samples) or independent)
                    )
                    if include_disabled:
                        results.append(
                            dict(id=data["id"], enabled=enabled, label=label if enabled else "")
                        )
                    elif enabled:
                        results.append(dict(id=data["id"], file_key=data["file_key"], label=label))
                return results

        return await run_io(read)

    async def disable(self, cid: int, sticker_id: str) -> bool:
        def write():
            with self.db.connect() as conn:
                return bool(
                    conn.execute(
                        "UPDATE sys_cache SET val=json_set(val,'$.disabled',1) WHERE key=?",
                        (f"sticker:{cid}:{sticker_id}",),
                    ).rowcount
                )

        return await run_io(write)
