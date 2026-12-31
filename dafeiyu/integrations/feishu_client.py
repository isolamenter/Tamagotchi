from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import secrets

import httpx
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.padding import PKCS7

from dafeiyu.config import AppConfig
from dafeiyu.domain.feishu_content import outgoing_text
from dafeiyu.domain.image import image_type
from dafeiyu.repositories.system_repo import SystemRepository
from dafeiyu.runtime import RuntimeState

log = logging.getLogger("dafeiyu")


class DeliveryRejected(RuntimeError):
    """A send was stopped locally or explicitly rejected, with no delivery."""


class UnreviewedInputs(DeliveryRejected):
    """A group message is still awaiting the contribution withdrawal check."""


def receipt_id(value: object) -> str:
    """An incomplete success response is ambiguous. It must not authorize a retry."""
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("Feishu send returned no message_id")
    return value.strip()


class FeishuClient:
    # 飞书 tenant_access_token 失效/过期的业务码，命中则刷新缓存重试一次。
    _TOKEN_EXPIRED_CODES = {99991661, 99991663, 99991668}

    def __init__(
        self,
        config: AppConfig,
        system_repo: SystemRepository,
        runtime: RuntimeState,
    ):
        self.config = config
        self.system_repo = system_repo
        self.runtime = runtime
        self._bot_lock = asyncio.Lock()
        self.http = httpx.AsyncClient(timeout=30.0)

    async def close(self) -> None:
        await self.http.aclose()

    def decrypt(self, encrypt_str: str) -> str:
        key = hashlib.sha256(self.config.feishu_encrypt_key.encode("utf-8")).digest()
        data = base64.b64decode(encrypt_str, validate=True)
        if len(data) < 32 or len(data) % 16:
            raise ValueError("Invalid encrypted event length")
        iv, ct = data[:16], data[16:]
        cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
        decryptor = cipher.decryptor()
        padded = decryptor.update(ct) + decryptor.finalize()
        unpadder = PKCS7(128).unpadder()
        return (unpadder.update(padded) + unpadder.finalize()).decode("utf-8")

    async def get_tenant_access_token(self) -> str:
        async with self.runtime.token_lock:
            cached = await self.system_repo.get_sys_cache("tenant_access_token")
            if cached:
                return cached
            resp = await self.http.post(
                f"{self.config.feishu_base}/auth/v3/tenant_access_token/internal",
                json={
                    "app_id": self.config.feishu_app_id,
                    "app_secret": self.config.feishu_app_secret,
                },
            )
            if resp.status_code != 200:
                raise RuntimeError(f"get tenant_access_token http {resp.status_code}")
            data = resp.json()
            if data.get("code") != 0:
                raise RuntimeError("Feishu authentication failed")
            token = data["tenant_access_token"]
            try:
                expires_in = float(data.get("expire", 7000))
            except (TypeError, ValueError):
                expires_in = 7000.0
            await self.system_repo.set_sys_cache("tenant_access_token", token, expires_in - 60)
            return token

    async def get_bot_open_id(self) -> str:
        async with self._bot_lock:
            cached = await self.system_repo.get_sys_cache("bot_open_id")
            if cached:
                return cached
            data = await self._authed_request(
                "GET", f"{self.config.feishu_base}/bot/v3/info", label="bot info"
            )
            if not isinstance(data, dict) or data.get("code") != 0:
                raise RuntimeError("Feishu bot info request failed")
            open_id = ((data.get("bot") or {}).get("open_id") or "").strip()
            if not open_id:
                raise RuntimeError("Feishu bot info missing open_id")
            await self.system_repo.set_sys_cache("bot_open_id", open_id)
            return open_id

    async def _authed_request(
        self,
        method: str,
        url: str,
        *,
        label: str,
        headers: dict | None = None,
        **kwargs,
    ) -> dict | None:
        """带 tenant token 的请求；命中 token 失效码时清缓存刷新并重试一次。
        非 JSON 响应返回 None（调用方按失败处理）。"""
        data: dict | None = None
        for attempt in range(2):
            token = await self.get_tenant_access_token()
            req_headers = {"Authorization": f"Bearer {token}", **(headers or {})}
            resp = await self.http.request(method, url, headers=req_headers, **kwargs)
            try:
                data = resp.json()
            except Exception:
                log.error("%s: non-JSON response (status=%s)", label, resp.status_code)
                return None
            if resp.is_server_error or resp.status_code == 408:
                # Gateway failures cannot establish that Feishu rejected a send.
                return None
            if (
                isinstance(data, dict)
                and data.get("code") in self._TOKEN_EXPIRED_CODES
                and attempt == 0
            ):
                log.warning(
                    "%s: tenant token rejected (code=%s), refreshing and retrying",
                    label,
                    data.get("code") if isinstance(data, dict) else None,
                )
                await self.system_repo.delete_sys_cache("tenant_access_token")
                continue
            if resp.is_error and isinstance(data, dict) and data.get("code") == 0:
                return None
            return data
        return data

    async def chat_member_names(self, chat_id: str) -> dict[str, str]:
        """群成员展示名（open_id → name），需 im:chat.members:read；不返回机器人。"""
        names: dict[str, str] = {}
        page_token = ""
        while True:
            params = {"member_id_type": "open_id", "page_size": 100}
            if page_token:
                params["page_token"] = page_token
            data = await self._authed_request(
                "GET",
                f"{self.config.feishu_base}/im/v1/chats/{chat_id}/members",
                label="chat members",
                params=params,
            )
            if not isinstance(data, dict) or data.get("code") != 0:
                code = data.get("code") if isinstance(data, dict) else None
                log.warning("chat members failed code=%s", code if type(code) is int else "invalid")
                raise RuntimeError("Feishu chat members failed")
            body = data.get("data") or {}
            for item in body.get("items") or []:
                open_id, name = item.get("member_id"), (item.get("name") or "").strip()
                if open_id and name:
                    names[open_id] = name
            page_token = body.get("page_token") or ""
            if not body.get("has_more") or not page_token:
                return names

    async def add_reaction(self, message_id: str, emoji_type: str) -> str:
        """需 im:message.reactions:write_only（或 im:message）；返回 reaction_id。"""
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/im/v1/messages/{message_id}/reactions",
            label="add reaction",
            headers={"Content-Type": "application/json; charset=utf-8"},
            json={"reaction_type": {"emoji_type": emoji_type}},
        )
        reaction_id = ((data or {}).get("data") or {}).get("reaction_id") or ""
        if not data or data.get("code") != 0 or not reaction_id:
            raise RuntimeError(
                "Feishu add reaction failed (code=%s)"
                % (data.get("code") if isinstance(data, dict) else "invalid_response")
            )
        return reaction_id

    async def delete_reaction(self, message_id: str, reaction_id: str) -> None:
        data = await self._authed_request(
            "DELETE",
            f"{self.config.feishu_base}/im/v1/messages/{message_id}/reactions/{reaction_id}",
            label="delete reaction",
        )
        if not data or data.get("code") != 0:
            raise RuntimeError(
                "Feishu delete reaction failed (code=%s)"
                % (data.get("code") if isinstance(data, dict) else "invalid_response")
            )

    async def is_in_chat(self, chat_id: str) -> bool:
        data = await self._authed_request(
            "GET",
            f"{self.config.feishu_base}/im/v1/chats/{chat_id}/members/is_in_chat",
            label="bot membership",
        )
        member = (
            (data.get("data") or {}).get("is_in_chat") if data and data.get("code") == 0 else None
        )
        if not isinstance(member, bool):
            raise RuntimeError("Feishu bot membership unknown")
        return member

    async def get_message(self, chat_id: str, message_id: str) -> dict | None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", message_id):
            return None
        data = await self._authed_request(
            "GET",
            f"{self.config.feishu_base}/im/v1/messages/{message_id}",
            label="quoted message",
        )
        if not data or data.get("code") != 0:
            return None
        items = (data.get("data") or {}).get("items") or []
        target = [m for m in items if isinstance(m, dict) and m.get("message_id") == message_id]
        if len(target) != 1 or target[0].get("chat_id") != chat_id or target[0].get("deleted"):
            return None
        return target[0]

    async def _send(
        self,
        chat_id: str,
        kind: str,
        content: dict,
        *,
        uuid: str,
        reply_to: str = "",
        reply_in_thread: bool = False,
    ) -> str:
        body = {"msg_type": kind, "content": json.dumps(content, ensure_ascii=False)}
        endpoint = f"{self.config.feishu_base}/im/v1/messages"
        if uuid:
            body["uuid"] = uuid
        if reply_to:
            endpoint += f"/{reply_to}/reply"
            if reply_in_thread:
                body["reply_in_thread"] = True
        else:
            body["receive_id"] = chat_id
        data = await self._authed_request(
            "POST",
            endpoint,
            label="send message",
            params=None if reply_to else {"receive_id_type": "chat_id"},
            json=body,
        )
        if isinstance(data, dict) and data.get("code") not in (None, 0):
            log.error("message rejected (code=%s)", data["code"])
            raise DeliveryRejected("Feishu message rejected")
        if not data or data.get("code") != 0:
            raise RuntimeError("Feishu send result unknown")
        return receipt_id((data.get("data") or {}).get("message_id"))

    async def reply_text(
        self, message_id: str, text: str, *, uuid: str = "", reply_in_thread: bool = False
    ) -> str:
        return await self._send(
            "",
            *outgoing_text(text),
            uuid=uuid,
            reply_to=message_id,
            reply_in_thread=reply_in_thread,
        )

    async def send_text(self, chat_id: str, text: str, *, uuid: str = "") -> str:
        return await self._send(chat_id, *outgoing_text(text), uuid=uuid)

    async def send_card(self, chat_id: str, card: dict, *, uuid: str = "") -> str:
        return await self._send(chat_id, "interactive", card, uuid=uuid)

    async def send_image(
        self, chat_id: str, image_key: str, *, uuid: str = "", thread_parent: str = ""
    ) -> str:
        return await self._send(
            chat_id,
            "image",
            {"image_key": image_key},
            uuid=uuid,
            reply_to=thread_parent,
            reply_in_thread=bool(thread_parent),
        )

    async def send_sticker(
        self,
        chat_id: str,
        file_key: str,
        *,
        uuid: str,
        thread_parent: str = "",
        reply_to: str = "",
    ) -> str:
        return await self._send(
            chat_id,
            "sticker",
            {"file_key": file_key},
            uuid=uuid,
            reply_to=thread_parent or reply_to,
            reply_in_thread=bool(thread_parent),
        )

    async def reply_audio(
        self, message_id: str, file_key: str, *, uuid: str, reply_in_thread: bool = False
    ) -> str:
        return await self._send(
            "",
            "audio",
            {"file_key": file_key},
            uuid=uuid,
            reply_to=message_id,
            reply_in_thread=reply_in_thread,
        )

    # token 失效/缺 scope 的业务码：命中则清缓存换新 token 重试一次。
    # 99991672 = 应用缺 scope（发版后旧 token 无新权限，换新即好）。
    _TOKEN_REFRESH_CODES = frozenset({99991661, 99991663, 99991668, 99991672})

    async def _download(
        self, path: str, key: str, limit: int, *, resource_type: str = ""
    ) -> bytes | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            return None
        for attempt in range(2):
            token = await self.get_tenant_access_token()
            async with self.http.stream(
                "GET",
                f"{self.config.feishu_base}/im/v1/{path}/{key}",
                headers={"Authorization": f"Bearer {token}"},
                params={"type": resource_type} if resource_type else None,
            ) as resp:
                failure = resp.status_code != 200 or resp.headers.get(
                    "content-type", ""
                ).startswith("application/json")
                buf = bytearray()
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    if len(buf) + len(chunk) > (65536 if failure else limit):
                        return None
                    buf.extend(chunk)
                if not failure:
                    return bytes(buf) if buf else None
                try:
                    code = json.loads(buf).get("code")
                except (ValueError, AttributeError):
                    code = None
                if attempt == 0 and (
                    resp.status_code in (401, 403) or code in self._TOKEN_REFRESH_CODES
                ):
                    await self.system_repo.delete_sys_cache("tenant_access_token")
                    continue
                log.warning("resource unavailable: status=%s", resp.status_code)
                return None
        return None

    async def download_image(self, message_id: str, image_key: str) -> bytes | None:
        return await self._download(
            f"messages/{message_id}/resources", image_key, 20 * 1024 * 1024, resource_type="image"
        )

    async def download_file(self, message_id: str, file_key: str, limit: int) -> bytes | None:
        return await self._download(
            f"messages/{message_id}/resources", file_key, limit, resource_type="file"
        )

    async def download_uploaded_image(self, image_key: str) -> bytes | None:
        return await self._download("images", image_key, 20 * 1024 * 1024)

    async def download_uploaded_audio(self, file_key: str) -> bytes | None:
        data = await self._download("files", file_key, 8 * 1024 * 1024)
        return data if data and data.startswith(b"OggS") and b"OpusHead" in data[:128] else None

    async def recognize_audio(self, pcm: bytes) -> str:
        if not 0 < len(pcm) < 60 * 32000 or len(pcm) % 2:
            raise ValueError("Expected mono 16 kHz PCM under a minute")
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/speech_to_text/v1/speech/file_recognize",
            label="audio recognition",
            json={
                "speech": {"speech": base64.b64encode(pcm).decode("ascii")},
                "config": {
                    "file_id": secrets.token_hex(8),
                    "format": "pcm",
                    "engine_type": "16k_auto",
                },
            },
        )
        if not data or data.get("code") != 0:
            return ""
        return ((data.get("data") or {}).get("recognition_text") or "").strip()

    async def upload_audio(self, opus: bytes, duration_ms: int) -> str:
        if duration_ms <= 0 or not opus.startswith(b"OggS") or b"OpusHead" not in opus[:128]:
            raise ValueError("Expected Ogg Opus with a known duration")
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/im/v1/files",
            label="upload audio",
            data={"file_type": "opus", "file_name": "voice.opus", "duration": str(duration_ms)},
            files={"file": ("voice.opus", opus, "audio/ogg")},
        )
        if not data or data.get("code") != 0:
            return ""
        return (data.get("data") or {}).get("file_key") or ""

    async def upload_image(self, image_bytes: bytes) -> str | None:
        mime = image_type(image_bytes)
        extension = mime.split("/")[-1] if mime.startswith("image/") else "bin"
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/im/v1/images",
            label="upload image",
            data={"image_type": "message"},
            files={"image": (f"dafeiyu.{extension}", image_bytes, mime)},
        )
        if not data or data.get("code") != 0:
            log.error(
                "upload image failed (code=%s)",
                data.get("code") if isinstance(data, dict) else "invalid_response",
            )
            return None
        return (data.get("data") or {}).get("image_key")

    async def update_card_message(self, message_id: str, card: dict) -> None:
        data = await self._authed_request(
            "PATCH",
            f"{self.config.feishu_base}/im/v1/messages/{message_id}",
            label="update card",
            headers={"Content-Type": "application/json; charset=utf-8"},
            json={"content": json.dumps(card, ensure_ascii=False)},
        )
        if not data or data.get("code") != 0:
            log.error(
                "update card failed (code=%s)",
                data.get("code") if isinstance(data, dict) else "invalid_response",
            )
            raise RuntimeError("Feishu update card failed")
