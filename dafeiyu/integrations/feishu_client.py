from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging

import httpx
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.padding import PKCS7

from dafeiyu.config import AppConfig
from dafeiyu.domain.image import image_type
from dafeiyu.repositories.system_repo import SystemRepository
from dafeiyu.runtime import RuntimeState

log = logging.getLogger("dafeiyu")


class DeliveryRejected(RuntimeError):
    """A send was stopped locally or explicitly rejected, with no delivery."""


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
            if not data or data.get("code") != 0:
                raise RuntimeError(
                    "Feishu chat members failed (code=%s)"
                    % (data.get("code") if isinstance(data, dict) else "invalid_response")
                )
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

    async def reply_text(self, message_id: str, text: str) -> str:
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/im/v1/messages/{message_id}/reply",
            label="reply",
            headers={"Content-Type": "application/json; charset=utf-8"},
            json={
                "msg_type": "text",
                "content": json.dumps({"text": text}, ensure_ascii=False),
            },
        )
        if isinstance(data, dict) and data.get("code") not in (None, 0):
            log.error("reply rejected (code=%s)", data["code"])
            raise DeliveryRejected("Feishu reply rejected")
        if not data or data.get("code") != 0:
            log.error(
                "reply failed (code=%s)",
                data.get("code") if isinstance(data, dict) else "invalid_response",
            )
            raise RuntimeError("Feishu reply failed")
        return receipt_id((data.get("data") or {}).get("message_id"))

    async def send_text(self, chat_id: str, text: str) -> str:
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/im/v1/messages",
            label="send",
            params={"receive_id_type": "chat_id"},
            headers={"Content-Type": "application/json; charset=utf-8"},
            json={
                "receive_id": chat_id,
                "msg_type": "text",
                "content": json.dumps({"text": text}, ensure_ascii=False),
            },
        )
        if isinstance(data, dict) and data.get("code") not in (None, 0):
            log.error("message rejected (code=%s)", data["code"])
            raise DeliveryRejected("Feishu message rejected")
        if not data or data.get("code") != 0:
            log.error(
                "send failed (code=%s)",
                data.get("code") if isinstance(data, dict) else "invalid_response",
            )
            raise RuntimeError("Feishu send failed")
        return receipt_id((data.get("data") or {}).get("message_id"))

    # token 失效/缺 scope 的业务码：命中则清缓存换新 token 重试一次。
    # 99991672 = 应用缺 scope（发版后旧 token 无新权限，换新即好）。
    _TOKEN_REFRESH_CODES = frozenset({99991661, 99991663, 99991668, 99991672})

    async def download_image(self, message_id: str, image_key: str) -> bytes | None:
        """把图片消息的二进制下到内存（不落盘）。

        拿不到 / 超限 / 非图片流都安静返回 None，调用方按「读图失败」继续走文本链路。
        """
        if not message_id or not image_key:
            return None
        for attempt in range(2):
            token = await self.get_tenant_access_token()
            resp = await self.http.get(
                f"{self.config.feishu_base}/im/v1/messages/{message_id}/resources/{image_key}",
                headers={"Authorization": f"Bearer {token}"},
                params={"type": "image"},
            )
            if resp.status_code in (401, 403):
                await self.system_repo.delete_sys_cache("tenant_access_token")
                if attempt == 0:
                    continue
            if resp.status_code != 200:
                if (
                    resp.headers.get("content-type", "").startswith("application/json")
                    and attempt == 0
                ):
                    try:
                        body_code = resp.json().get("code")
                    except Exception:
                        body_code = None
                    if body_code in self._TOKEN_REFRESH_CODES:
                        await self.system_repo.delete_sys_cache("tenant_access_token")
                        continue
                log.warning(
                    "download image failed: status=%s body=%r",
                    resp.status_code,
                    resp.text[:200],
                )
                return None
            data = resp.content
            if not data or len(data) > 20 * 1024 * 1024:
                log.warning(
                    "download image rejected: empty or oversize (%d bytes)",
                    len(data or b""),
                )
                return None
            return data
        return None

    async def download_uploaded_image(self, image_key: str) -> bytes | None:
        """读取本应用以 message 类型上传的图片；被删除或非本应用上传时返回 None。"""
        for attempt in range(2):
            token = await self.get_tenant_access_token()
            resp = await self.http.get(
                f"{self.config.feishu_base}/im/v1/images/{image_key}",
                headers={"Authorization": f"Bearer {token}"},
            )
            if resp.status_code == 200 and not resp.headers.get("content-type", "").startswith(
                "application/json"
            ):
                data = resp.content
                return data if data and len(data) <= 20 * 1024 * 1024 else None
            try:
                code = resp.json().get("code")
            except Exception:
                code = None
            if attempt == 0 and (
                resp.status_code in (401, 403) or code in self._TOKEN_REFRESH_CODES
            ):
                await self.system_repo.delete_sys_cache("tenant_access_token")
                continue
            log.warning("download uploaded image failed: status=%s code=%s", resp.status_code, code)
            return None
        return None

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

    async def send_image(self, chat_id: str, image_key: str) -> str:
        """发送独立图片消息（msg_type=image），内存直传不落盘。"""
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/im/v1/messages",
            label="send image",
            params={"receive_id_type": "chat_id"},
            headers={"Content-Type": "application/json; charset=utf-8"},
            json={
                "receive_id": chat_id,
                "msg_type": "image",
                "content": json.dumps({"image_key": image_key}, ensure_ascii=False),
            },
        )
        if not data or data.get("code") != 0:
            log.error(
                "send image failed (code=%s)",
                data.get("code") if isinstance(data, dict) else "invalid_response",
            )
            raise RuntimeError("Feishu send image failed")
        return receipt_id((data.get("data") or {}).get("message_id"))

    async def send_card(self, chat_id: str, card: dict) -> str:
        data = await self._authed_request(
            "POST",
            f"{self.config.feishu_base}/im/v1/messages",
            label="send card",
            params={"receive_id_type": "chat_id"},
            headers={"Content-Type": "application/json; charset=utf-8"},
            json={
                "receive_id": chat_id,
                "msg_type": "interactive",
                "content": json.dumps(card, ensure_ascii=False),
            },
        )
        if isinstance(data, dict) and data.get("code") not in (None, 0):
            log.error("message rejected (code=%s)", data["code"])
            raise DeliveryRejected("Feishu message rejected")
        if not data or data.get("code") != 0:
            log.error(
                "send card failed (code=%s)",
                data.get("code") if isinstance(data, dict) else "invalid_response",
            )
            raise RuntimeError("Feishu send card failed")
        return receipt_id((data.get("data") or {}).get("message_id"))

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
