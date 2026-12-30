"""One browser session per group, scoped to the identity verified by Feishu."""

import asyncio
import hmac
import secrets
import time
from dataclasses import dataclass

from dafeiyu.integrations.house_client import HouseClient, house_link, house_slug
from dafeiyu.repositories.house_repo import HouseRepository


@dataclass(frozen=True)
class Member:
    slug: str
    cid: int
    chat: str
    user: str
    group_name: str
    name: str
    token: str
    expires: float

    @property
    def identity(self):
        return self.cid, self.chat, self.user


class HouseService:
    def __init__(self, config, conversations, feishu, campaigns):
        self.config, self.conversations, self.campaigns = config, conversations, campaigns
        self.client = HouseClient(config, feishu)
        self.repo = HouseRepository(conversations.db, config)
        self._sessions: dict[str, Member] = {}
        self._logins = {}
        self._install_lock = asyncio.Lock()

    async def entry(self, cid, chat, kind):
        async def active():
            await asyncio.to_thread(self.repo.check, cid, chat)

        url = house_link(self.config, cid)
        if not url:
            raise PermissionError
        async with self._install_lock:
            await active()
            if kind == "link":
                return {"url": url}
            message = await self.client.install(chat, url, kind, active)
            return {"url": url, "message": message}

    async def start(self, slug, page):
        groups = await self.conversations.tick_targets()
        group = next((g for g in groups if house_slug(self.config, g["id"]) == slug), None)
        if not group:
            raise PermissionError
        cid, chat = group["id"], group["chat_id"]
        await asyncio.to_thread(self.repo.check, cid, chat)
        state, verifier, proof = (secrets.token_urlsafe(32) for _ in range(3))
        now = time.monotonic()
        for key, item in list(self._logins.items()):
            if item[0] <= now or len(self._logins) >= 1024:
                del self._logins[key]
        self._logins[state] = (now + 300, proof, verifier, slug, cid, chat, page)
        return self.client.authorize(state, verifier), proof

    async def finish(self, state, browser, code):
        login = self._logins.get(state)
        if (
            not login
            or not code
            or login[0] <= time.monotonic()
            or not hmac.compare_digest(login[1].encode(), browser.encode())
        ):
            raise PermissionError
        _, _, verifier, slug, cid, chat, page = self._logins.pop(state)
        await asyncio.to_thread(self.repo.check, cid, chat)
        profile, token, ttl = await self.client.exchange(code, verifier)
        await self.client.verify_membership(chat, token)
        info = await self.client.chat_request(chat)
        if info.get("chat_mode") not in ("group", "topic"):
            raise PermissionError
        now = time.monotonic()
        ttl = min(ttl, 1800)
        member = Member(
            slug,
            cid,
            chat,
            profile["open_id"],
            info.get("name") or "当前群",
            profile.get("name") or "本人",
            token,
            now + ttl,
        )
        await asyncio.to_thread(self.repo.check, *member.identity)
        for key, old in list(self._sessions.items()):
            if old.expires <= now or len(self._sessions) >= 4096:
                del self._sessions[key]
        sid = secrets.token_urlsafe(32)
        self._sessions[sid] = member
        return slug, sid, ttl, page

    def logout(self, sid):
        self._sessions.pop(sid, None)

    async def authenticate(self, slug, sid):
        member = self._sessions.get(sid)
        if not member or member.slug != slug or member.expires <= time.monotonic():
            raise PermissionError
        try:
            await asyncio.to_thread(self.repo.check, *member.identity)
            await self.client.verify_membership(member.chat, member.token)
        except Exception:
            self.logout(sid)
            raise
        return member

    async def book(self, member):
        campaigns = self.campaigns.repo if self.campaigns.enabled else None
        book = await asyncio.to_thread(self.repo.book, *member.identity, campaigns)
        return dict(book, group=member.group_name, name=member.name)

    async def update(self, member, changes):
        result = await asyncio.to_thread(self.repo.update, *member.identity, changes, member.name)
        self.conversations.runtime.advance_dialogue(member.cid)
        return result

    async def media(self, member, mid, kind):
        async def key():
            return await asyncio.to_thread(self.repo.attachment, *member.identity, mid, kind)

        file_key = await key()
        if not file_key:
            return None
        bot = self.client.bot
        fetch = bot.download_uploaded_image if kind == "image" else bot.download_uploaded_audio
        content = await fetch(file_key)
        # Permissions and publication may both change during a slow download.
        await self.client.verify_membership(member.chat, member.token)
        return content if file_key == await key() else None
