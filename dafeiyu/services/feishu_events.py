"""Short webhook transactions and restartable message processing."""

import asyncio
import json
import logging
import re
import time

from dafeiyu.repositories.campaign_repo import recall_card
from dafeiyu.repositories.conversation_repo import AdmissionPending
from dafeiyu.repositories.feishu_records import identifier, inbox_key, reaction, reaction_target
from dafeiyu.repositories.sqlite import run_io
from dafeiyu.repositories.visibility import invalidate, put, recalled, revision, stop_group, value

log = logging.getLogger("dafeiyu")

RECEIVE = "im.message.receive_v1"
RECALL = "im.message.recalled_v1"
REACTIONS = {"im.message.reaction.created_v1", "im.message.reaction.deleted_v1"}
ADDED = "im.chat.member.bot.added_v1"
REMOVED = "im.chat.member.bot.deleted_v1"
DISBANDED = "im.chat.disbanded_v1"
LEFT = "im.chat.member.user.deleted_v1"
JOINED = "im.chat.member.user.added_v1"
GROUP_EVENTS = {ADDED, REMOVED, DISBANDED, JOINED, LEFT, "im.chat.updated_v1"}


def _id(raw):
    return raw if isinstance(raw, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,256}", raw) else ""


def _obj(raw):
    return raw if isinstance(raw, dict) else {}


def _stamp(raw):
    return int(raw) if re.fullmatch(r"[0-9]{1,18}", str(raw)) else 0


def _group_event(conn, kind, cid, chat, event, stamp):
    conn.execute(
        "DELETE FROM sys_cache WHERE key IN (?,?)",
        (f"chat_member_names:{chat}", f"member_refresh:{chat}"),
    )
    if kind in {ADDED, REMOVED, DISBANDED}:
        key = f"membership:{chat}"
        previous = json.loads(value(conn, key, "{}"))
        if (
            stamp < previous.get("at", 0)
            or previous.get("kind") == DISBANDED
            or (stamp == previous.get("at") and kind == ADDED)
        ):
            return
        put(conn, key, dict(kind=kind, at=stamp))
        if kind == ADDED:
            conn.execute("DELETE FROM sys_cache WHERE key=?", (f"absent:{chat}",))
        else:
            conn.execute(
                "DELETE FROM sys_cache WHERE key IN (?,?)",
                (f"verify:{chat}", f"verify_since:{chat}"),
            )
            put(conn, f"absent:{chat}", kind)
            if cid:
                # A new membership does not reinstate the old group's permissions.
                conn.execute(
                    "UPDATE sys_cache SET val='disabled' WHERE key=? AND val='group'",
                    (f"chat_type:{cid}",),
                )
                stop_group(conn, cid, removed=True)
                return cid
            # The very first @ may still be waiting for the bot identity.
            conn.execute(
                """DELETE FROM sys_cache WHERE key GLOB 'inbox:*'
                AND json_extract(val,'$.message.chat_id')=?""",
                (chat,),
            )
    if kind in {JOINED, LEFT} and cid:
        changed = False
        for member in event.get("users") if isinstance(event.get("users"), list) else []:
            uid = _id(_obj(_obj(member).get("user_id")).get("open_id"))
            if uid:
                key = f"departed:{cid}:{uid}"
                watermark = f"member_time:{cid}:{uid}"
                last = int(value(conn, watermark, 0))
                if stamp < last or (stamp == last and kind == JOINED):
                    continue
                put(conn, watermark, stamp)
                if kind == LEFT:
                    changed = True
                    put(conn, key, stamp or 1)
                else:
                    conn.execute("DELETE FROM sys_cache WHERE key=?", (key,))
        if changed:
            invalidate(conn, cid, changed={"no_followup"})
            return cid
    if isinstance(event.get("name"), str):
        put(conn, f"chat_name:{chat}", event["name"][:200])


def _recall(conn, tenant, chat, cid, mid):
    if not mid:
        return
    if not chat:
        target = reaction_target(conn, tenant, mid)
        if not target:
            put(conn, f"recall_tenant:{tenant}:{mid}", time.time())
            return
        cid, chat = target
    if recalled(conn, chat, mid):
        return
    put(conn, f"recall:{chat}:{mid}", time.time())
    conn.execute("DELETE FROM sys_cache WHERE key=?", (inbox_key(chat, mid),))
    if cid:
        recall_card(conn, cid, mid)
        row = conn.execute(
            "SELECT id FROM messages WHERE conversation_id=? AND source_message_id=?", (cid, mid)
        ).fetchone()
        if row:
            invalidate(conn, cid, row[0], platform_id=mid)
        elif (
            value(conn, f"media:{cid}:{mid}")
            or conn.execute(
                "SELECT 1 FROM sys_cache WHERE key GLOB ? AND json_extract(val,'$.parent_id')=? LIMIT 1",
                (f"link:{cid}:*", mid),
            ).fetchone()
        ):
            # Media without its own messages row can already have been quoted.
            first = conn.execute(
                """SELECT MIN(m.ts) FROM messages m JOIN sys_cache l
                   ON l.key='link:' || m.conversation_id || ':' || m.source_message_id
                   WHERE m.conversation_id=? AND json_extract(l.val,'$.parent_id')=?""",
                (cid, mid),
            ).fetchone()[0]
            invalidate(
                conn, cid, platform_id=mid, since=first if first is not None else time.time()
            )
        conn.execute(
            "DELETE FROM sys_cache WHERE key IN (?,?)",
            (f"media:{cid}:{mid}", f"narration:{cid}:{mid}"),
        )
        conn.execute(
            "DELETE FROM sys_cache WHERE key GLOB ?", (f"reaction:{cid}:{identifier(mid)}:*",)
        )
        return cid


def _react(conn, tenant, event, add):
    uid = _id(_obj(event.get("user_id")).get("open_id"))
    emoji = _id(_obj(event.get("reaction_type")).get("emoji_type"))
    mid = _id(event.get("message_id"))
    at = _stamp(event.get("action_time"))
    if (
        not all((uid, emoji, mid, at))
        or event.get("operator_type") != "user"
        or emoji.lower() == "typing"
    ):
        return
    data = dict(uid=uid, emoji=emoji, mid=mid, at=at, chat=_id(event.get("chat_id")))
    if not reaction(conn, tenant, data, add):
        key = "waiting_reaction:" + identifier(tenant, mid, uid, emoji, at, add)
        conn.execute(
            "INSERT OR IGNORE INTO sys_cache(key,val,expires_at) VALUES(?,?,?)",
            (key, json.dumps([tenant, data, add]), time.time() + 120),
        )


class FeishuEvents:
    def __init__(self, config, conversations, reply):
        self.config, self.conversations, self.reply = config, conversations, reply
        self.db, self.runtime = conversations.db, conversations.runtime
        self.accept_lock = asyncio.Lock()
        self.running = {}

    def _accept(self, header, event):
        kind, tenant = header["event_type"], header["tenant_key"]
        msg = _obj(event.get("message"))
        chat = _id((msg if kind == RECEIVE else event).get("chat_id"))
        if kind == RECEIVE:
            sender = _obj(event.get("sender"))
            mid = _id(msg.get("message_id"))
            if (
                not chat
                or not mid
                or msg.get("chat_type") != "group"
                or sender.get("sender_type") != "user"
                or not _id(_obj(sender.get("sender_id")).get("open_id"))
            ):
                return
        elif kind in GROUP_EVENTS:
            if not chat or event.get("app_id", header["app_id"]) != header["app_id"]:
                return
        elif kind not in REACTIONS and kind != RECALL:
            return
        elif event.get("chat_type") == "p2p":
            return
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            event_key = identifier(header["app_id"], tenant, header["event_id"])
            if not conn.execute(
                "INSERT OR IGNORE INTO event_dedup VALUES(?,?)", (event_key, time.time())
            ).rowcount:
                return
            cid = None
            if chat:
                key = f"tenant:{chat}"
                if value(conn, key, tenant) != tenant:
                    return
                conn.execute("INSERT OR IGNORE INTO sys_cache(key,val) VALUES(?,?)", (key, tenant))
                row = conn.execute(
                    "SELECT id FROM conversations WHERE chat_id=?", (chat,)
                ).fetchone()
                cid = row[0] if row else None
            if kind in REACTIONS:
                _react(conn, tenant, event, kind.endswith(".created_v1"))
                return
            if kind == RECALL:
                return _recall(conn, tenant, chat, cid, _id(event.get("message_id")))
            if kind in GROUP_EVENTS:
                stamp = _stamp(header.get("create_time")) or int(time.time() * 1000)
                return _group_event(conn, kind, cid, chat, event, stamp)
            if recalled(conn, chat, mid) or value(conn, f"absent:{chat}"):
                return
            if cid and value(conn, f"chat_type:{cid}", "group") != "group":
                return
            if (
                cid is None
                and not msg.get("mentions")
                and not conn.execute(
                    """SELECT 1 FROM sys_cache WHERE key GLOB 'inbox:*'
                   AND json_extract(val,'$.message.chat_id')=?
                   AND json_extract(val,'$.app_id')=? AND json_extract(val,'$.tenant_key')=?
                   AND json_array_length(val,'$.message.mentions')>0 LIMIT 1""",
                    (chat, header["app_id"], tenant),
                ).fetchone()
            ):
                return
            key = inbox_key(chat, mid)
            if value(conn, key) or value(conn, "received:" + identifier(chat, mid)):
                return
            if cid and (
                value(conn, f"link:{cid}:{mid}")
                or conn.execute(
                    "SELECT 1 FROM messages WHERE conversation_id=? AND source_message_id=? LIMIT 1",
                    (cid, mid),
                ).fetchone()
            ):
                return
            # A verified new group delivery can resolve unknown membership.
            # Replaying an older event must not do that.
            if value(conn, f"verify:{chat}") is not None:
                sent = _stamp(msg.get("create_time"))
                check_started = int(value(conn, f"verify_since:{chat}", 0))
                if check_started and check_started <= sent <= int(time.time() * 1000):
                    conn.execute(
                        "DELETE FROM sys_cache WHERE key IN (?,?)",
                        (f"verify:{chat}", f"verify_since:{chat}"),
                    )
            if cid and msg.get("message_type") in ("sticker", "audio", "media", "file"):
                owner = f"owner:{mid}"
                put(conn, owner, cid if int(value(conn, owner, cid)) == cid else 0)
            # Discard the verification token and irrelevant envelope fields.
            fields = (
                "message_id",
                "chat_type",
                "chat_id",
                "message_type",
                "content",
                "content_v2",
                "mentions",
                "create_time",
                "thread_id",
                "root_id",
                "parent_id",
            )
            data = {
                "sender": {
                    "sender_type": "user",
                    "sender_id": {"open_id": sender["sender_id"]["open_id"]},
                },
                "message": {k: msg[k] for k in fields if k in msg},
                "accepted_revision": revision(conn, cid) if cid else 0,
                "awaiting_admission": cid is None,
                "app_id": header["app_id"],
                "tenant_key": tenant,
            }
            put(conn, key, data)
            put(conn, "received:" + identifier(chat, mid), time.time())
            return key

    async def accept(self, header, event):
        async with self.accept_lock:
            result = await asyncio.to_thread(self._accept, header, event)
            if isinstance(result, int):
                self.runtime.advance_dialogue(result)
                return
            return result

    def _pending(self, key):
        # Fetch in committed arrival order, including earlier records if the HTTP
        # server dispatched the second callback first. Never expose inbox content.
        with self.db.connect() as conn:
            rows = conn.execute(
                """SELECT key,val FROM sys_cache WHERE key GLOB 'inbox:*'
                   AND (? IS NULL OR rowid <= (SELECT rowid FROM sys_cache WHERE key=?))
                   ORDER BY rowid""",
                (key, key),
            )
            result = []
            for row in rows:
                event = json.loads(row["val"])
                chat = event["message"]["chat_id"]
                if (
                    not value(conn, f"verify:{chat}")
                    and event["app_id"] == self.config.feishu_app_id
                    and self.config.feishu_tenant_key in ("", event["tenant_key"])
                    and event["tenant_key"] == value(conn, f"tenant:{chat}")
                ):
                    result.append((row["key"], event))
            return result

    async def process(self, key=None):
        async with self.accept_lock:
            for item, event in await run_io(lambda: self._pending(key)):
                if item != key and event.get("retry_after", 0) > time.time():
                    continue
                if item not in self.running:
                    self.running[item] = self.runtime.spawn(self._handle(item, event))
            task = self.running.get(key)
        if task:
            await asyncio.shield(task)

    def _defer(self, key):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            raw = value(conn, key)
            if raw is None:
                return
            event = json.loads(raw)
            attempts = min(6, event.get("attempts", 0) + 1)
            event.update(
                attempts=attempts, retry_after=time.time() + min(300, 15 * 2 ** (attempts - 1))
            )
            conn.execute(
                "UPDATE sys_cache SET val=? WHERE key=?",
                (json.dumps(event, ensure_ascii=False), key),
            )

    async def _handle(self, key, event):
        try:
            # Observer inbox rows are removed atomically by append_observer_batch.
            buffered = await self.reply.handle_message_event(event)
            if buffered == 0:
                # A direct input without a send reservation remains recoverable.
                await run_io(lambda: self._defer(key))
            elif buffered is None:
                await self.reply.system.delete_sys_cache(key)
            else:
                await self.reply.observer.flush_observer_buffer(buffered)
        except AdmissionPending:
            # Leave the original row in place for the next membership sweep.
            return
        except Exception as exc:
            log.warning("Feishu processing deferred error=%s", type(exc).__name__)
            await run_io(lambda: self._defer(key))
        finally:
            self.running.pop(key, None)

    def _reconcile(self):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """DELETE FROM sys_cache WHERE expires_at<=?
                         AND (key GLOB 'reaction:*' OR key GLOB 'reaction_done:*' OR key GLOB 'waiting_reaction:*' OR key GLOB 'voice:*' OR key GLOB 'media:*')""",
                (time.time(),),
            )
            for row in conn.execute(
                "SELECT key,val FROM sys_cache WHERE key GLOB 'waiting_reaction:*' LIMIT 256"
            ).fetchall():
                if reaction(conn, *json.loads(row[1])):
                    conn.execute("DELETE FROM sys_cache WHERE key=?", (row[0],))

    def _verify_targets(self, startup):
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for entry in conn.execute(
                """SELECT key, val FROM sys_cache WHERE key GLOB 'verify_delivery:*'
                   AND json_extract(val,'$.due')<=?""",
                (time.time(),),
            ).fetchall():
                conn.execute(
                    """INSERT OR IGNORE INTO sys_cache(key,val)
                    SELECT 'verify:' || chat_id,'0' FROM conversations c
                    JOIN sys_cache t ON t.key='chat_type:' || c.id WHERE id=? AND t.val='group'""",
                    (json.loads(entry["val"])["cid"],),
                )
                conn.execute("DELETE FROM sys_cache WHERE key=?", (entry["key"],))
            if startup:
                conn.execute("""INSERT OR REPLACE INTO sys_cache(key,val)
                   SELECT 'verify:' || chat_id, '0' FROM conversations c JOIN sys_cache t
                   ON t.key='chat_type:' || c.id WHERE t.val IN ('group','disabled')
                   AND NOT EXISTS (SELECT 1 FROM sys_cache WHERE key='absent:' || c.chat_id)""")
                conn.execute(
                    """INSERT OR REPLACE INTO sys_cache(key,val)
                   SELECT DISTINCT 'verify:' || json_extract(val,'$.message.chat_id'), '0'
                   FROM sys_cache WHERE key GLOB 'inbox:*' AND json_extract(val,'$.app_id')=?
                   AND (?='' OR json_extract(val,'$.tenant_key')=?)""",
                    (
                        self.config.feishu_app_id,
                        self.config.feishu_tenant_key,
                        self.config.feishu_tenant_key,
                    ),
                )
            rows = [
                dict(row)
                for row in conn.execute(
                    """SELECT c.id,substr(v.key,8) AS chat_id,v.val AS marker FROM sys_cache v
                   LEFT JOIN conversations c ON c.chat_id=substr(v.key,8)
                   WHERE v.key GLOB 'verify:*' AND CAST(v.val AS REAL)<=? LIMIT 100""",
                    (time.time(),),
                )
            ]

            now_ms = int(time.time() * 1000)
            for row in rows:
                put(conn, f"verify_since:{row['chat_id']}", now_ms)
            return rows

    def _verified(self, row, status):
        chat, cid = row["chat_id"], row["id"]
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            key = f"verify:{chat}"
            if value(conn, key) != row["marker"]:
                return
            if status is None:
                put(conn, key, time.time() + 300)
                return
            if not status:
                _group_event(conn, REMOVED, cid, chat, {}, int(time.time() * 1000))
            conn.execute("DELETE FROM sys_cache WHERE key IN (?,?)", (key, f"verify_since:{chat}"))

    async def prepare_startup(self):
        # Register the verification gates before any other loop or route can send.
        await run_io(lambda: self._verify_targets(True))

    async def membership(self, chat):
        tenant = await self.reply.system.get_sys_cache(f"tenant:{chat}")
        if tenant and self.config.feishu_tenant_key and tenant != self.config.feishu_tenant_key:
            return None
        try:
            async with asyncio.timeout(4):
                return await self.reply.delivery.feishu.is_in_chat(chat)
        except Exception as exc:
            log.warning("group membership unknown error=%s", type(exc).__name__)
            return None

    async def verify(self, startup=False):
        async def check(row):
            status = await self.membership(row["chat_id"])
            await run_io(lambda: self._verified(row, status))

        rows = await run_io(lambda: self._verify_targets(startup))
        for i in range(0, len(rows), 4):
            await asyncio.gather(*(check(row) for row in rows[i : i + 4]))

    async def run_loop(self):
        while True:
            try:
                await self.verify()
                await run_io(self._reconcile)
                await self.process()
            except Exception as exc:
                log.warning("Feishu recovery deferred error=%s", type(exc).__name__)
            await asyncio.sleep(15)
