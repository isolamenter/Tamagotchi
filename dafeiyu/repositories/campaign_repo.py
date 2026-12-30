"""One record per shared card and per participant. No synthetic chat messages."""

import hashlib
import json
import re
import secrets
import time
from collections import Counter
from uuid import uuid4

from dafeiyu.domain.campaign import DAY, check_text
from dafeiyu.repositories import visibility
from dafeiyu.repositories.conversation_repo import active_group
from dafeiyu.repositories.feishu_records import identifier, summary
from dafeiyu.repositories.reflection_repo import read, write
from dafeiyu.repositories.visibility import invalidate, recalled
from dafeiyu.repositories.visibility import value as cached

PUBLIC = ("id", "title", "status", "deadline", "kind", "options", "participants", "result")
ADMIN = (*PUBLIC, "delivery", "message_id", "revision", "displayed", "request_id")
UNAVAILABLE = "这张卡片已失效或不属于当前群"


def _all(conn, cid):
    return [
        json.loads(r[0])
        for r in conn.execute("SELECT val FROM sys_cache WHERE key GLOB ?", (f"campaign:{cid}:*",))
    ]


def _entry_key(c, user):
    # Use a different pseudonym per activity. No directory of who voted for whom.
    actor = hashlib.sha256(f"{c['id']}/{user}".encode()).hexdigest()
    return f"campaign_entry:{c['id']}:{actor}"


def _entries(conn, c):
    rows = conn.execute(
        "SELECT val FROM sys_cache WHERE key GLOB ?", (f"campaign_entry:{c['id']}:*",)
    )
    for row in rows:
        entry = json.loads(row[0])
        if entry["value"]:
            yield dict(id=entry["id"], value=entry["value"])


def _source(c):
    # Results are immutable. Link the approval to the exact submission without
    # exposing the activity handle, the submitter or their draft in a model call.
    prefix = "CN" if c["kind"] == "naming" else "CV"
    return prefix + identifier(c["scope"], c["cid"], c["id"], c["adopted"])[:20]


def member_work_ids(conn, cid, uid):
    return {
        _source(c)
        for c in _all(conn, cid)
        if c["kind"] == "naming"
        and c.get("adopted")
        and c.get("result")
        and read(conn, _entry_key(c, uid)).get("id") == c["adopted"]
    }


def _eligible(conn, c, scope):
    return (
        (scope is None or c["scope"] == scope)
        and cached(conn, f"tenant:{c['chat_id']}") == c["scope"][1]
        and active_group(conn, c["cid"], c["chat_id"])
        and not recalled(conn, c["chat_id"], c["message_id"])
    )


def _approved(conn, cid, *, scope=None, writing=False):
    """The original card is the source of truth. Never turn votes into chat evidence."""
    if visibility.publication_blocked(conn, cid):
        return
    restricted = []
    if writing:
        restricted = [
            row[0].split(":", 2)[-1]
            for row in conn.execute(
                "SELECT key FROM sys_cache WHERE key GLOB ? AND json_extract(val,'$.no_public')=1",
                (f"member:{cid}:*",),
            )
        ]
    for c in _all(conn, cid):
        if (
            c["status"] != "closed"
            or not c["result"]
            or c["delivery"] != "sent"
            or not _eligible(conn, c, scope)
        ):
            continue
        if c["kind"] == "naming" and any(
            read(conn, _entry_key(c, user)).get("id") == c["adopted"] for user in restricted
        ):
            continue
        yield c


def adopted_works(conn, cid, *, scope=None, writing=False):
    """Anonymous public settings, separate from inferred daily items and their quota."""
    for c in _approved(conn, cid, scope=scope, writing=writing):
        if c["kind"] != "naming" or not c.get("adopted"):
            continue
        yield dict(
            id=_source(c),
            kind="work",
            title=c["result"],
            aliases=[c["title"]],
            summary=f"本群为「{c['title']}」选定的名字是「{c['result']}」",
            ts=c["at"],
            expires=0,
            revision=1,
            evidence=[],
            invitation="",
        )


def available_work(conn, cid, work_id, *, writing=False):
    return any(work["id"] == work_id for work in adopted_works(conn, cid, writing=writing))


def _save(conn, c):
    suffix = f"{c['cid']}:{c['id']}"
    write(conn, f"campaign:{suffix}", c)
    due = None
    if c["delivery"] == "sent" and c["status"] in ("open", "review", "closed"):
        if c["displayed"] < c["revision"] and time.time() < c["created"] + 14 * DAY:
            due = c["retry"]
        if c["status"] != "closed":
            cutoff = c["deadline"] if c["status"] == "open" else c["created"] + 13 * DAY
            due = cutoff if due is None else min(cutoff, due)
    if due is None:
        conn.execute("DELETE FROM sys_cache WHERE key=?", (f"campaign_due:{suffix}",))
    else:
        write(conn, f"campaign_due:{suffix}", due)


def _close(c, now, result="", entry_id=""):
    c.update(status="closed", at=now, result=result, adopted=entry_id)
    c["revision"] += 1


def _advance(conn, c, now):
    """Called under a write lock, also on restart before refreshing the card."""
    if c["status"] == "open" and now >= c["deadline"]:
        if c["kind"] == "vote":
            counts = Counter(e["value"] for e in _entries(conn, c))
            _close(c, now, "\n".join(f"{v}  {counts[v]} 票" for v in c["options"]))
        else:
            c["status"] = "review"
            c["revision"] += 1
    if c["status"] == "review" and (not c["participants"] or now >= c["created"] + 13 * DAY):
        _close(c, now)


def close_group(conn, cid):
    """Disable unfinished campaigns atomically with local or platform removal."""
    for c in _all(conn, cid):
        if c["status"] in ("open", "review"):
            c["status"] = "cancelled"
            _save(conn, c)


def recall_card(conn, cid, message_id):
    target = read(conn, f"campaign_message:{message_id}")
    if target.get("cid") != cid:
        return
    c = read(conn, f"campaign:{cid}:{target['id']}")
    if c and c["message_id"] == message_id and c["status"] != "recalled":
        if c["result"]:
            invalidate(conn, cid, since=c["at"], campaign_id=_source(c))
        c.update(status="recalled", result="")
        _save(conn, c)


def _withdraw(conn, c, key, entry, stamp):
    # Keep the ordering marker even if the matching submission has not arrived yet.
    write(conn, key, dict(value="", id="", stamp=stamp))
    if not entry.get("value"):
        return
    c["participants"] -= 1
    c["revision"] += 1
    if c.get("adopted") == entry["id"]:
        # Retain the opaque approval ID for audit, never the withdrawn content.
        c.update(result="", withdrawn_at=stamp)
        invalidate(conn, c["cid"], since=c["at"], campaign_id=_source(c))
    _save(conn, c)


def revoke_contributions(conn, cid, open_id, at=None):
    """The person has explicitly withdrawn their entire naming contribution."""
    stamp = int((at or time.time()) * 1_000_000)
    for c in _all(conn, cid):
        if c["kind"] != "naming" or c["status"] not in ("open", "review", "closed"):
            continue
        key = _entry_key(c, open_id)
        entry = read(conn, key)
        if entry.get("stamp", 0) > stamp or int(c["created"] * 1_000_000) > stamp:
            continue
        if entry.get("value") or c["status"] == "open":
            _withdraw(conn, c, key, entry, stamp)


def feedback(conn, cid, after, until, *, with_source=False, scope=None):
    """Only reviewed anonymous works and poll totals, never attributed evidence."""
    results = []
    for c in _approved(conn, cid, scope=scope, writing=True):
        if not after < c["at"] <= until:
            continue
        item = {k: c[k] for k in ("kind", "title", "result", "participants", "at")}
        reactions = summary(conn, cid, c["message_id"])
        if reactions["people"]:
            item["card_reactions"] = reactions
        if with_source:
            item.update(_source=_source(c), _version=c["at"])
        results.append(item)
    return results


class CampaignRepository:
    def __init__(self, db, config):
        self.db = db
        self.scope = [config.feishu_app_id, config.feishu_tenant_key]

    def _get(self, conn, cid, token):
        c = read(conn, f"campaign:{cid}:{token}")
        if not c or not _eligible(conn, c, self.scope):
            raise ValueError(UNAVAILABLE)
        return c

    def reserve(self, cid, chat, request_id, title, kind, options, deadline):
        title = check_text(title, limit=60)
        options = [check_text(v) for v in options]
        naming = kind == "naming" and not options
        vote = kind == "vote" and 2 <= len(options) <= 8 and len(options) == len(set(options))
        if not naming and not vote:
            raise ValueError("征名无需选项，投票须有 2 到 8 个不同的选项")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{8,64}", request_id):
            raise ValueError("请提供本次操作的唯一标识")
        details = dict(title=title, kind=kind, options=options, deadline=deadline)
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not active_group(conn, cid, chat) or cached(conn, f"tenant:{chat}") != self.scope[1]:
                raise ValueError(UNAVAILABLE)
            key = f"campaign_request:{cid}:{request_id}"
            prior = read(conn, key)
            if prior:
                c = self._get(conn, cid, prior["id"])
                if any(c[k] != v for k, v in details.items()):
                    raise ValueError("同一操作标识不可用于不同活动")
                return c, False
            now = time.time()
            if not now < deadline < now + 13 * DAY:
                raise ValueError("截止时间须在未来 13 天内")
            c = dict(
                id=uuid4().hex,
                cid=cid,
                chat_id=chat,
                scope=self.scope,
                request_id=request_id,
                created=now,
                participants=0,
                status="open",
                result="",
                delivery="uncertain",
                message_id="",
                revision=1,
                displayed=0,
                retry=0,
                **details,
            )
            write(conn, key, {"id": c["id"]})
            _save(conn, c)
            return c, True

    def receipt(self, original, message_id):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            # Do not resurrect an activity cancelled during the flight.
            c = read(conn, f"campaign:{original['cid']}:{original['id']}")
            if message_id:
                c.update(delivery="sent", message_id=message_id, displayed=1)
                if recalled(conn, c["chat_id"], message_id):
                    c["status"] = "recalled"
                write(
                    conn, f"campaign_message:{message_id}", {k: c[k] for k in ("cid", "id", "kind")}
                )
            else:
                c.update(delivery="rejected", status="cancelled")
            _save(conn, c)
            return c

    def metrics(self, cid):
        with self.db.connect() as conn:
            return [
                dict(
                    id=c["id"],
                    kind=c["kind"],
                    participants=c["participants"],
                    accepted_callbacks=c.get("accepted_callbacks", 0),
                    group_messages=int(c["delivery"] == "sent"),
                    unconfirmed=int(c["delivery"] == "uncertain"),
                    card_updates=c.get("card_updates", 0),
                    update_failures=c.get("update_failures", 0),
                )
                for c in _all(conn, cid)
                if c["scope"] == self.scope
            ]

    def listing(self, cid, user=None):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self.list_in_transaction(conn, cid, user)

    def list_in_transaction(self, conn, cid, user):
        if not active_group(conn, cid) or (user and cached(conn, f"departed:{cid}:{user}")):
            raise ValueError(UNAVAILABLE)
        results = []
        blocked = user and visibility.publication_blocked(conn, cid)
        now = time.time()
        for c in sorted(_all(conn, cid), key=lambda x: x["created"], reverse=True):
            if c["scope"] != self.scope or (user and not _eligible(conn, c, self.scope)):
                continue
            if c["delivery"] == "sent":
                revision = c["revision"]
                _advance(conn, c, now)
                if c["revision"] != revision:
                    _save(conn, c)
            if user is None:
                item = {k: c[k] for k in ADMIN}
                item["entries"] = list(_entries(conn, c)) if c["status"] == "review" else []
            else:
                if c["delivery"] != "sent" or c["status"] in ("cancelled", "recalled"):
                    continue
                item = {k: c[k] for k in PUBLIC}
                if blocked:
                    item["result"] = ""
                item["mine"] = read(conn, _entry_key(c, user)).get("value", "")
            results.append(item)
        return results

    def action(self, cid, user, token, op, value, callback=None):
        if not user or not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError(UNAVAILABLE)
        with self.db.connect() as conn:
            conn.execute("PRAGMA busy_timeout=800")
            conn.execute("BEGIN IMMEDIATE")
            if callback:
                origin = read(conn, f"campaign_message:{callback['message']}")
                if not origin or origin["id"] != token:
                    raise ValueError(UNAVAILABLE)
                cid = origin["cid"]
            c = self._get(conn, cid, token)
            if (
                c["delivery"] != "sent"
                or c["status"] in ("cancelled", "recalled")
                or cached(conn, f"departed:{cid}:{user}")
            ):
                raise ValueError(UNAVAILABLE)
            now = time.time()
            stamp = int(now * 1_000_000)
            if callback:
                if c["message_id"] != callback["message"] or c["chat_id"] != callback["chat"]:
                    raise ValueError(UNAVAILABLE)
                if not conn.execute(
                    "INSERT OR IGNORE INTO event_dedup(event_id,created_at) VALUES (?,?)",
                    (callback["event"], now),
                ).rowcount:
                    return "已处理过这次操作"
                # Count only newly accepted clicks. A failed validation below
                # rolls this back along with the event reservation.
                c["accepted_callbacks"] = c.get("accepted_callbacks", 0) + 1
                write(conn, f"campaign:{cid}:{token}", c)
                stamp = callback["stamp"]
                if stamp > int((now + 60) * 1_000_000):
                    raise ValueError(UNAVAILABLE)
            key = _entry_key(c, user)
            entry = read(conn, key)
            if op == "show":
                return entry.get("value") or "还没有提交"
            if c["status"] != "open" or now >= c["deadline"]:
                # Only an authenticated house request may remove a work after closing.
                if callback or op != "withdraw" or c["kind"] != "naming":
                    raise ValueError("本次活动已截止")
            if entry.get("stamp", 0) >= stamp:
                return "已保留较新的操作，请查看本人的记录"
            if op == "withdraw":
                _withdraw(conn, c, key, entry, stamp)
                return "已撤回"
            if op == "vote" and callback and c["kind"] == "vote":
                if type(value) is not int or not 0 <= value < len(c["options"]):
                    raise ValueError("投票选项无效")
                value = c["options"][value]
            elif op != "submit" or (callback and c["kind"] != "naming"):
                raise ValueError(UNAVAILABLE)
            elif c["kind"] == "vote":
                if value not in c["options"]:
                    raise ValueError("投票选项无效")
            else:
                value = check_text(value, entry=True)
            if not entry.get("value"):
                c["participants"] += 1
                c["revision"] += 1
                _save(conn, c)
            write(conn, key, dict(value=value, id=secrets.token_hex(12), stamp=stamp))
            return "已保存，截止前可以修改"

    def finish(self, cid, token, entry_id):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            c = self._get(conn, cid, token)
            now = time.time()
            if c["delivery"] != "sent" or c["kind"] != "naming" or now < c["deadline"]:
                raise ValueError("仅可审核已截止的征名")
            _advance(conn, c, now)
            if c["status"] != "review":
                raise ValueError("征名已结束或不可用")
            result = ""
            if entry_id:
                if visibility.publication_blocked(conn, cid):
                    raise ValueError("本群有使用限制待核对，请稍后再试")
                result = next((e["value"] for e in _entries(conn, c) if e["id"] == entry_id), "")
                if not result:
                    raise ValueError("投稿已变更，请重新核对")
                check_text(result, entry=True)
            _close(c, now, result, entry_id)
            _save(conn, c)
            return c

    def due(self):
        with self.db.connect() as conn:
            rows = conn.execute(
                """SELECT key FROM sys_cache
                WHERE key GLOB 'campaign_due:*' AND CAST(val AS REAL)<=?
                ORDER BY CAST(val AS REAL)""",
                (time.time(),),
            )
            due = []
            for (key,) in rows:
                _, cid, token = key.split(":")
                c = read(conn, f"campaign:{cid}:{token}")
                if (
                    c
                    and _eligible(conn, c, self.scope)
                    and not visibility.publication_blocked(conn, int(cid))
                ):
                    due.append((int(cid), token))
                    if len(due) == 20:
                        break
            return due

    def prepare(self, cid, token):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            c = read(conn, f"campaign:{cid}:{token}")
            if (
                not c
                or not _eligible(conn, c, self.scope)
                or visibility.publication_blocked(conn, cid)
            ):
                # Verification in progress is temporary. Only the transaction
                # which cancels, recalls or displays the card retires its due key.
                return None
            now = time.time()
            _advance(conn, c, now)
            _save(conn, c)
            if (
                c["delivery"] == "sent"
                and c["status"] in ("open", "review", "closed")
                and c["revision"] > c["displayed"]
                and c["retry"] <= now
                and now < c["created"] + 14 * DAY
            ):
                return c
            return None

    def displayed(self, original, success):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            c = read(conn, f"campaign:{original['cid']}:{original['id']}")
            if success:
                c["card_updates"] = c.get("card_updates", 0) + 1
                c["displayed"] = original["revision"]
                c["retry"] = 0
            else:
                c["update_failures"] = c.get("update_failures", 0) + 1
                c["retry"] = time.time() + 15
            _save(conn, c)
