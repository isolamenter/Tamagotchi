"""Feishu OAuth and optional chat navigation. User tokens never enter the bot cache."""

import base64
import hashlib
import hmac
from urllib.parse import urlencode

from dafeiyu.config import AppConfig
from dafeiyu.integrations.feishu_client import FeishuClient

SCOPE = "im:chat.members:read"
NAME = "大肥鱼的小屋"
MENU = "找大肥鱼"
SECTIONS = {
    "": "她的小屋",
    "dream": "最近的梦",
    "diary": "日记本",
    "works": "共同创作",
    "me": "我的设置",
}


def house_slug(config: AppConfig, cid: int) -> str:
    # Routing only. Possession of this (shareable) link confers no access.
    key = f"house:{config.feishu_app_id}:{config.feishu_tenant_key}:{cid}"
    return hmac.new(config.feishu_app_secret.encode(), key.encode(), "sha256").hexdigest()[:32]


def house_link(config: AppConfig, cid: int) -> str:
    if not config.house_url or not config.feishu_tenant_key:
        return ""
    return f"{config.house_url}/house/{house_slug(config, cid)}"


def _data(result: dict | None) -> dict:
    if not result or result.get("code") != 0 or not isinstance(result.get("data"), dict):
        raise PermissionError
    return result["data"]


class HouseClient:
    def __init__(self, config: AppConfig, bot: FeishuClient):
        self.config = config
        self.bot = bot
        self.callback = f"{config.house_url}/house/oauth/callback"

    def authorize(self, state: str, verifier: str) -> str:
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        params = {
            "client_id": self.config.feishu_app_id,
            "redirect_uri": self.callback,
            "response_type": "code",
            "scope": SCOPE,
            "state": state,
            "code_challenge": challenge.rstrip(b"=").decode(),
            "code_challenge_method": "S256",
            "target_tenant": self.config.feishu_tenant_key,
        }
        return "https://accounts.feishu.cn/open-apis/authen/v1/authorize?" + urlencode(params)

    async def exchange(self, code: str, verifier: str) -> tuple[dict, str, int]:
        response = await self.bot.http.post(
            "https://accounts.feishu.cn/oauth/v3/token",
            data={
                "grant_type": "authorization_code",
                "client_id": self.config.feishu_app_id,
                "client_secret": self.config.feishu_app_secret,
                "code": code,
                "redirect_uri": self.callback,
                "code_verifier": verifier,
                "scope": SCOPE,
            },
        )
        response.raise_for_status()
        data = response.json()
        if data.get("code") != 0 or not data.get("access_token") or data["expires_in"] <= 0:
            raise PermissionError
        token = data["access_token"]
        profile = await self.user_get("/authen/v1/user_info", token)
        if not profile.get("open_id") or profile.get("tenant_key") != self.config.feishu_tenant_key:
            raise PermissionError
        return profile, token, data["expires_in"]

    async def user_get(self, path: str, token: str) -> dict:
        response = await self.bot.http.get(
            self.config.feishu_base + path, headers={"Authorization": f"Bearer {token}"}
        )
        response.raise_for_status()
        return _data(response.json())

    async def verify_membership(self, chat: str, token: str):
        data = await self.user_get(f"/im/v1/chats/{chat}/members/is_in_chat", token)
        if data.get("is_in_chat") is not True or not await self.bot.is_in_chat(chat):
            raise PermissionError

    async def chat_request(self, chat: str, path="", **kwargs) -> dict:
        data = await self.bot._authed_request(
            "POST" if "json" in kwargs else "GET",
            f"{self.config.feishu_base}/im/v1/chats/{chat}{path}",
            label="house navigation",
            **kwargs,
        )
        return _data(data)

    async def install(self, chat: str, url: str, entry: str, active) -> str:
        info = await self.chat_request(chat)
        if info.get("chat_mode") != "group":
            raise ValueError("仅普通群支持添加此入口，请使用小屋链接")
        if entry == "tab":
            data = await self.chat_request(chat, "/chat_tabs/list_tabs")
            tabs = data["chat_tabs"]
            if any((tab.get("tab_content") or {}).get("url") == url for tab in tabs):
                return "群里已有小屋标签页"
            if any(tab.get("tab_name") == NAME for tab in tabs):
                raise ValueError("已有同名标签页，请先确认现有入口")
            path = "/chat_tabs"
            body = {
                "chat_tabs": [{"tab_name": NAME, "tab_type": "url", "tab_content": {"url": url}}]
            }
        else:
            data = await self.chat_request(chat, "/menu_tree")
            items = data["menu_tree"]["chat_menu_top_levels"]
            for item in items:
                for node in (item, *item.get("children", [])):
                    link = node["chat_menu_item"].get("redirect_link") or {}
                    if link.get("common_url") == url:
                        return "群里已有小屋菜单"
            if len(items) >= 3 or any(item["chat_menu_item"]["name"] == MENU for item in items):
                raise ValueError("群菜单已满或已有同名入口，请使用小屋链接")
            path = "/menu_tree"
            group = {
                "chat_menu_item": {"name": MENU, "action_type": "NONE"},
                "children": [
                    {
                        "chat_menu_item": {
                            "name": name,
                            "action_type": "REDIRECT_LINK",
                            "redirect_link": {"common_url": f"{url}#{page}" if page else url},
                        }
                    }
                    for page, name in SECTIONS.items()
                ],
            }
            body = {"menu_tree": {"chat_menu_top_levels": [group]}}
        await active()
        await self.chat_request(chat, path, json=body)
        return "已添加小屋入口"
