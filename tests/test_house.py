"""Synthetic group members only. Exercise the actual OAuth, chat and resource HTTP clients."""

import asyncio
import base64
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
from fastapi.testclient import TestClient

from dafeiyu.app import create_app
from dafeiyu.integrations.house_client import house_link
from dafeiyu.repositories.identity_repo import IdentityRepository
from dafeiyu.repositories.reflection_repo import read, write
from dafeiyu.repositories.visibility import invalidate, put, visible
from tests.helpers import alias, fact, make_config

ORIGIN = "https://home.example.invalid"
GM = {"X-GM-Token": "admin-fixture"}
USER = "ou_alice"


class HouseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = make_config(
            str(Path(self.tmp.name) / "house.db"),
            FEISHU_TENANT_KEY="test-tenant",
            HOUSE_URL=ORIGIN,
            FEISHU_CAMPAIGNS_ENABLED="true",
        )
        app = create_app(config)
        self.c = app.state.container
        self.web = TestClient(app, base_url=ORIGIN, follow_redirects=False)
        self.cid = asyncio.run(self.c.conversation_repo.get_or_create_conversation("oc_group"))
        self.other = asyncio.run(self.c.conversation_repo.get_or_create_conversation("oc_other"))
        self.here = house_link(config, self.cid)
        self.gm = f"/gm/conversations/{self.cid}/house"
        self.tenant = config.feishu_tenant_key
        self.active = {"Bearer bot": True, "Bearer member": True}
        self.posts = []
        self.menu = []
        self.tabs = []
        self.mode = "topic"
        self.media_hook = None
        for chat in ("oc_group", "oc_other"):
            asyncio.run(self.c.system_repo.set_sys_cache(f"tenant:{chat}", self.tenant))
        asyncio.run(self.c.feishu.close())
        self.c.feishu.http = httpx.AsyncClient(transport=httpx.MockTransport(self.transport))

    def tearDown(self):
        self.web.close()
        asyncio.run(self.c.feishu.close())
        asyncio.run(self.c.llm.close())
        self.tmp.cleanup()

    def transport(self, request):
        path, auth = request.url.path, request.headers.get("Authorization")

        def ok(**data):
            return httpx.Response(200, json={"code": 0, "data": data})

        if path == "/oauth/v3/token":
            self.assertEqual(request.url.host, "accounts.feishu.cn")
            fields = parse_qs(request.content.decode())
            self.assertEqual(fields["redirect_uri"], [ORIGIN + "/house/oauth/callback"])
            self.assertEqual(fields["client_id"], ["fixture"])
            self.assertEqual(fields["scope"], ["im:chat.members:read"])
            digest = hashlib.sha256(fields["code_verifier"][0].encode()).digest()
            self.assertEqual(self.challenge, base64.urlsafe_b64encode(digest).decode().rstrip("="))
            return httpx.Response(
                200, json={"code": 0, "access_token": "member", "expires_in": 1200}
            )
        if path.endswith("/authen/v1/user_info"):
            self.assertEqual(auth, "Bearer member")
            return ok(open_id=USER, tenant_key=self.tenant, name="小雨")
        if path.endswith("/tenant_access_token/internal"):
            return httpx.Response(200, json={"code": 0, "tenant_access_token": "bot"})
        if path.endswith("/oc_group/members/is_in_chat"):
            return ok(is_in_chat=self.active[auth])
        self.assertEqual(auth, "Bearer bot")
        if path.endswith("/oc_group"):
            return ok(name="摸鱼研究所", chat_mode=self.mode)
        if request.method == "POST":
            self.posts.append(json.loads(request.content))
            return ok()
        if path.endswith("/menu_tree"):
            return ok(menu_tree={"chat_menu_top_levels": self.menu})
        if path.endswith("/chat_tabs/list_tabs"):
            return ok(chat_tabs=self.tabs)
        if path.endswith("/images/img_photo"):
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\n")
        if path.endswith("/files/file_voice"):
            if self.media_hook:
                self.media_hook()
            return httpx.Response(200, content=b"OggS....OpusHead")
        self.fail(f"unexpected request {path}")

    def start(self, page=""):
        result = self.web.get(self.here + "/login", params={"page": page})
        self.assertEqual(result.status_code, 303)
        query = parse_qs(urlsplit(result.headers["location"]).query)
        self.challenge = query["code_challenge"][0]
        return "/house/oauth/callback?code=fixture&state=" + query["state"][0]

    def login(self):
        callback = self.start()
        result = self.web.get(callback)
        self.assertEqual(result.status_code, 303)
        self.assertTrue(self.here.endswith(result.headers["location"]))
        self.assertIn("HttpOnly", result.headers["set-cookie"])
        self.assertIn("Secure", result.headers["set-cookie"])
        self.assertNotIn("fixture", result.headers["location"])
        return callback

    def post(self, path, data):
        return self.web.post(self.here + path, json=data, headers={"Origin": ORIGIN})

    def test_account_group_tenant_csrf_and_replay(self):
        self.assertNotIn("摸鱼研究所", self.web.get(self.here).text)
        self.assertEqual(self.web.get(self.here + "/book", headers=GM).status_code, 401)
        self.assertEqual(self.web.post(self.gm, json={"entry": "link"}).status_code, 401)
        link = self.web.post(self.gm, json={"entry": "link"}, headers=GM).json()
        self.assertEqual(link, {"url": self.here})
        self.tenant = "wrong"
        callback = self.start()
        self.assertEqual(self.web.get(callback).status_code, 403)
        self.tenant = "test-tenant"
        callback = self.login()
        self.assertEqual(self.web.get(callback).status_code, 403)
        self.assertEqual(self.web.get("/gm/conversations").status_code, 401)
        self.assertEqual(self.web.get(self.here + "/me?open_id=someone").status_code, 400)
        prefs = self.web.get(self.here + "/me").json()["preferences"]
        self.assertEqual(self.post("/me", dict(prefs, open_id="someone")).status_code, 422)
        self.assertEqual(self.web.post(self.here + "/me", json=prefs).status_code, 403)
        other = house_link(self.c.config, self.other)
        cookie = self.web.cookies.get("__Secure-house")
        self.assertEqual(
            self.web.get(
                other + "/book", headers={"Cookie": f"__Secure-house={cookie}"}
            ).status_code,
            403,
        )
        self.assertEqual(self.post("/logout", {}).status_code, 204)
        self.assertEqual(self.web.get(self.here + "/book").status_code, 401)

    def test_published_media_and_revocation(self):
        msg = self.c.message_repo

        def post(cid, role, source, text, receipt):
            return asyncio.run(
                msg.append_message(cid, role, text, source=source, source_message_id=receipt)
            )

        send_id = asyncio.run(msg.begin_delivery(self.cid, "card", source="dream"))
        asyncio.run(msg.finish_delivery(send_id, "om_card"))
        mid = post(self.cid, "assistant", "dream", "云里有糖", "om_card")
        other = post(self.other, "assistant", "dream", "跨群", "om_other")
        post(self.cid, "assistant", "diary", "回执不明", "")
        post(self.cid, "user", "direct", "他人原文", "om_secret")
        asyncio.run(msg.record_published_card(self.cid, "om_card", "云里有糖", "img_photo"))
        with self.c.db.connect() as conn:
            write(
                conn, f"narration:{self.cid}:om_card", {"file_key": "file_voice", "duration": 2420}
            )
            write(conn, f"daily_diary:{self.cid}", {"text": "未发布"})
        audio = self.here + f"/media/{mid}/audio"
        self.assertEqual(self.web.get(audio).status_code, 401)
        self.login()
        self.assertEqual(self.web.get(audio).status_code, 404)
        self.assertEqual(self.web.get(self.here + "/book").json()["entries"], [])
        asyncio.run(msg.finish_delivery(send_id, "om_card", mid))
        result = self.web.get(self.here + "/book")
        self.assertEqual(result.headers["cache-control"], "no-store")
        self.assertEqual(result.json()["group"], "摸鱼研究所")
        self.assertEqual([e["text"] for e in result.json()["entries"]], ["云里有糖"])
        self.assertNotIn("om_card", result.text)
        self.assertNotIn("file_voice", result.text)
        self.assertNotIn("未发布", result.text)
        self.assertEqual(self.web.get(self.here + f"/media/{other}/image").status_code, 404)
        self.assertEqual(
            self.web.get(self.here + f"/media/{mid}/image").headers["content-type"], "image/png"
        )
        self.assertEqual(self.web.get(audio).headers["content-type"], "audio/ogg")

        def recall():
            with self.c.db.connect() as conn:
                invalidate(conn, self.cid, mid)

        self.media_hook = recall
        self.assertEqual(self.web.get(audio).status_code, 404)
        self.assertEqual(self.web.get(self.here + "/book").json()["entries"], [])
        self.assertEqual(self.web.get(self.here + f"/media/{mid}/image").status_code, 404)

    def test_loss_of_membership_and_disable_rechecked(self):
        for principal in self.active:
            self.login()
            self.active[principal] = False
            self.assertEqual(self.web.get(self.here + "/media/1/audio").status_code, 403)
            self.active[principal] = True
            self.assertEqual(self.web.get(self.here + "/book").status_code, 403)
        self.login()
        with self.c.db.connect() as conn:
            put(conn, f"departed:{self.cid}:{USER}", 1)
        self.assertEqual(self.web.get(self.here + "/me").status_code, 403)
        with self.c.db.connect() as conn:
            conn.execute("DELETE FROM sys_cache WHERE key=?", (f"departed:{self.cid}:{USER}",))
        self.login()
        asyncio.run(self.c.conversation_repo.set_group_enabled(self.cid, False))
        self.assertEqual(self.web.get(self.here + "/book").status_code, 403)

    def test_self_confirmed_only_stale_and_correction_overlay(self):
        self.login()
        original = "我叫小雨，我喜欢烘焙"
        mid = asyncio.run(
            self.c.message_repo.append_message(
                self.cid,
                "user",
                original,
                sender_open_id=USER,
                evidence_text=original,
                source_message_id="om_me",
            )
        )
        name = alias(USER, "小雨", mid, "我叫小雨")
        card = fact(USER, mid, "我喜欢烘焙", "喜欢烘焙", key="兴趣")
        now = time.time()
        for obj in [name, card]:
            obj["evidence"][0].update(ts=now, reporter_id=USER)
        card["reporter_ids"] = [USER]
        with self.c.db.connect() as conn:
            IdentityRepository.write_facts(
                conn,
                self.cid,
                [name],
                [
                    card,
                    dict(card, profile_key="关系", profile_category="relationship", what="私密"),
                    dict(card, profile_key="传闻", reporter_ids=["someone"], what="他人转述"),
                    dict(card, subject_ids=["someone"], what="别人的事实"),
                ],
                now,
                frozen=now,
            )
        personal = self.web.get(self.here + "/me").json()
        self.assertEqual([row["text"] for row in personal["facts"]], ["小雨", "喜欢烘焙"])
        self.assertNotIn("evidence", str(personal))
        prefs = dict(personal["preferences"], no_followup=True)
        self.assertEqual(self.post("/me", prefs).status_code, 200)
        self.assertEqual(self.post("/me", prefs).status_code, 409)
        correction = {
            "kind": "fact",
            "id": 1,
            "version": mid,
            "action": "correct",
            "text": "其实已改学画画",
        }
        self.assertEqual(self.post("/me", dict(correction, id=4)).status_code, 409)
        self.assertEqual(self.post("/me", dict(correction, version=mid + 1)).status_code, 409)
        self.assertEqual(self.post("/me", dict(correction, text=" ")).status_code, 409)
        self.assertIn("待核对", self.post("/me", correction).json()["message"])
        self.assertEqual(self.post("/me", correction).status_code, 409)
        self.assertEqual(self.web.get(self.here + "/me").json()["facts"], [])
        with self.c.db.connect() as conn:
            self.assertFalse(visible(conn, self.cid, mid))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 1)
            self.assertEqual(
                conn.execute("SELECT what FROM memories WHERE id=1").fetchone()[0], "喜欢烘焙"
            )
            self.assertEqual(
                read(conn, f"correction:{self.cid}:{USER}:fact:1")["text"], correction["text"]
            )

    def test_own_campaign_only(self):
        repo = self.c.services.campaigns.repo
        activity, _ = repo.reserve(
            self.cid, "oc_group", "naming123", "起个名字", "naming", [], time.time() + 60
        )
        repo.receipt(activity, "om_card")
        key = activity["id"]
        repo.action(self.cid, "bob", key, "submit", "他人的名字")
        self.login()
        path = f"/campaigns/{key}"
        self.assertEqual(
            self.post(path, {"action": "submit", "value": "一罐霞光"}).status_code, 200
        )
        page = self.web.get(self.here + "/book")
        self.assertNotIn("他人的名字", page.text)
        self.assertEqual(page.json()["campaigns"][0]["mine"], "一罐霞光")
        self.assertEqual(self.post(path, {"action": "withdraw"}).status_code, 200)
        self.assertEqual(self.web.get(self.here + "/book").json()["campaigns"][0]["mine"], "")

    def test_navigation_read_before_write(self):
        def add(entry):
            return self.web.post(self.gm, json={"entry": entry}, headers=GM)

        self.assertEqual(add("tab").status_code, 409)
        self.mode = "group"
        self.assertEqual(add("tab").status_code, 200)
        self.tabs = self.posts[-1]["chat_tabs"]
        self.assertEqual(self.tabs[0]["tab_content"]["url"], self.here)
        self.assertEqual(add("tab").status_code, 200)
        self.assertEqual(len(self.posts), 1)
        self.menu = [{"chat_menu_item": {"name": "已有菜单"}}] * 3
        self.assertEqual(add("menu").status_code, 409)
        self.assertEqual(len(self.posts), 1)
        self.menu.pop()
        self.assertEqual(add("menu").status_code, 200)
        item = self.posts[-1]["menu_tree"]["chat_menu_top_levels"][0]
        self.assertEqual(item["chat_menu_item"], {"name": "找大肥鱼", "action_type": "NONE"})
        links = [node["chat_menu_item"]["redirect_link"]["common_url"] for node in item["children"]]
        self.assertEqual(
            links, [self.here + suffix for suffix in ("", "#dream", "#diary", "#works", "#me")]
        )
        self.menu.append(item)
        self.assertEqual(add("menu").status_code, 200)
        self.assertEqual(len(self.posts), 2)
        callback = self.start("me")
        self.assertTrue(self.web.get(callback).headers["location"].endswith("#me"))
        self.assertEqual(self.web.get(self.here + "/me").json()["name"], "小雨")
