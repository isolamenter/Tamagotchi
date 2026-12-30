"""Route every browser request to the test ASGI app. Network and OAuth are fake."""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import httpx
from playwright.async_api import async_playwright, expect

from dafeiyu.app import create_app
from dafeiyu.integrations.house_client import house_link
from tests.helpers import FakeLLM, make_config

ORIGIN = "https://member.invalid"
CHAT = "oc_demo"
USER = "ou_alice"
TENANT = "tenant-test"
GM = {"X-GM-Token": "admin-fixture"}
OUT = Path(__file__).resolve().parents[1] / ".docs" / "preview"


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        cfg = make_config(
            str(Path(temp) / "member.sqlite"),
            FEISHU_TENANT_KEY=TENANT,
            HOUSE_URL=ORIGIN,
            FEISHU_CAMPAIGNS_ENABLED="true",
        )
        with patch("dafeiyu.app.LLMClient", return_value=FakeLLM()):
            app = create_app(cfg)
        c = app.state.container
        member = True
        counters = {"user": 0, "bot": 0}

        def gateway(req):
            auth = req.headers.get("authorization", "")
            path = req.url.path

            def ok(**data):
                return httpx.Response(200, json={"code": 0, "data": data})

            if path == "/oauth/v3/token":
                assert parse_qs(req.content.decode())["code"] == ["fake-authorization"]
                return httpx.Response(
                    200, json={"code": 0, "access_token": "member", "expires_in": 1200}
                )
            if path.endswith("/authen/v1/user_info"):
                return ok(open_id=USER, tenant_key=TENANT, name="小雨")
            if path.endswith("/tenant_access_token/internal"):
                return httpx.Response(
                    200, json={"code": 0, "tenant_access_token": "bot", "expire": 3600}
                )
            if path.endswith("/members/is_in_chat"):
                pending = "user" if auth == "Bearer member" else "bot"
                counters[pending] += 1
                return ok(is_in_chat=member if pending == "user" else True)
            if path.endswith("/im/v1/chats/" + CHAT):
                return ok(chat_mode="topic", name="摸鱼研究所")
            if path.endswith("/images/img_demo"):
                return httpx.Response(
                    200,
                    content=Path("dafeiyu/web/character.png").read_bytes(),
                    headers={"Content-Type": "image/png"},
                )
            raise RuntimeError(path)

        await c.feishu.http.aclose()
        c.feishu.http = httpx.AsyncClient(transport=httpx.MockTransport(gateway))
        c.feishu.send_card = AsyncMock(return_value="om_demo")
        c.feishu.update_card_message = AsyncMock()
        cid = await c.conversation_repo.get_or_create_conversation(CHAT)
        await c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)
        home = house_link(cfg, cid)
        other = await c.conversation_repo.get_or_create_conversation("oc_elsewhere")
        hidden = house_link(cfg, other)
        m = await c.message_repo.append_message(
            cid,
            "assistant",
            "今天有人来买一罐橘子味的朝霞。\n我尝了一点，有点酸，还有好多小气泡。开瓶的时候记得离太阳远一点，昨天差点喷到云上。",
            source="dream",
            source_message_id="om_dream",
        )
        await c.message_repo.record_published_card(
            cid,
            "om_dream",
            "今天有人来买一罐橘子味的朝霞。\n我尝了一点，有点酸，还有好多小气泡。开瓶的时候记得离太阳远一点，昨天差点喷到云上。",
            "img_demo",
        )
        await c.message_repo.append_message(
            cid,
            "assistant",
            "给小店门口挂了一串叮当响的风铃。每天听着铃声，慢慢醒过来。",
            source="diary",
            source_message_id="om_diary",
        )

        async def request(method, url, data=None, headers=None):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=ORIGIN
            ) as client:
                return await client.request(method, url, content=data, headers=headers)

        errors = []

        async def serve(route):
            req = route.request
            if urlsplit(req.url).netloc != "member.invalid":
                errors.append("Unexpected origin")
                return await route.abort()
            try:
                headers = await req.all_headers()
                response = await request(req.method, req.url, req.post_data_buffer, headers)
                assert not response.is_redirect and response.status_code < 500
                assert b"admin-fixture" not in response.content
                await route.fulfill(
                    status=response.status_code,
                    headers=dict(response.headers),
                    body=response.content,
                )
            except Exception as exc:
                errors.append(str(exc))
                await route.abort()

        async def authorization(ctx):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=ORIGIN
            ) as client:
                login = await client.get(home + "/login")
                state = parse_qs(urlsplit(login.headers["location"]).query)["state"][0]
                callback = await client.get(
                    ORIGIN + "/house/oauth/callback",
                    params={"state": state, "code": "fake-authorization"},
                )
                assert callback.status_code == 303
                cookies = [
                    dict(
                        name=cookie.name,
                        value=cookie.value,
                        domain=cookie.domain,
                        path=cookie.path,
                        secure=cookie.secure,
                        httpOnly=True,
                        sameSite="Lax",
                    )
                    for cookie in client.cookies.jar
                ]
                assert len(cookies) == 1
                await ctx.add_cookies(cookies)

        async def tab(page, name):
            await page.locator(f'button[data-tab="{name}"]').click()
            await page.wait_for_selector("main:not([aria-busy])", timeout=3000)
            assert await page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")

        async def checkapi(page, url):
            return await page.evaluate("url => fetch(url).then(r=>r.status)", url)

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                executable_path=os.environ.get("DAFEIYU_BROWSER_EXECUTABLE"),
                args=["--disable-background-networking"],
            )
            ctx = await browser.new_context(
                viewport={"width": 1300, "height": 850}, service_workers="block"
            )
            await ctx.route("**/*", serve)
            page = await ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(5000)
            await page.goto(home)
            await expect(page.locator(".login")).to_have_text("用飞书登录")
            await authorization(ctx)
            await page.reload()
            await expect(page.locator(".story img")).to_be_visible()
            await expect(page.locator("#identity")).to_contain_text("摸鱼研究所")
            assert await checkapi(page, hidden + "/book") in [401, 403]
            assert await checkapi(page, ORIGIN + "/gm/conversations") == 401
            assert await checkapi(page, home + "/book?user=another") == 400
            details = dict(
                conversation_id=cid,
                request_id="campaign-fixture",
                kind="naming",
                title="晚起霞光铺 · 第一罐朝霞",
                options=[],
                deadline=time.time() + 600,
            )
            result = await request(
                "POST",
                "/gm/campaigns",
                json.dumps(details),
                dict(GM, **{"Content-Type": "application/json"}),
            )
            token = result.json()["campaign"]["id"]
            await tab(page, "events")
            await page.get_by_label("投稿名字").fill("橘子汽水早晨")
            await page.get_by_role("button", name="提交名字").click()
            await expect(page.locator("main")).to_contain_text("我的投稿")
            await expect(page.locator("main")).to_contain_text("1 人参与")
            await page.get_by_label("投稿名字").fill("开瓶的早晨")
            await page.get_by_role("button", name="保存修改").click()
            await expect(page.locator("main")).to_contain_text("开瓶的早晨")
            await expect(page.locator("main")).to_contain_text("1 人参与")
            with patch("dafeiyu.repositories.campaign_repo.time") as clock:
                clock.time.return_value = details["deadline"] + 5
                review = (await c.services.campaigns.admin(cid))[0]
                await c.services.campaigns.finish(cid, token, review["entries"][0]["id"])
                await c.services.campaigns.flush()
            assert (
                c.feishu.send_card.await_count == 1
                and c.feishu.update_card_message.await_count == 1
            )
            for width in (1300, 390, 320):
                await page.set_viewport_size(dict(width=width, height=860))
                await tab(page, "recent")
                await expect(page.locator(".story img")).to_be_visible()
                await expect(page.locator("aside")).to_contain_text("开瓶的早晨")
                await page.screenshot(path=str(OUT / f"house-accepted-{width}.png"), full_page=True)
                for name in ("diary", "dream", "works", "events", "me"):
                    await tab(page, name)
                    if name == "works":
                        await expect(page.locator("main")).to_contain_text("开瓶的早晨")
                    if name == "me" and width == 390:
                        await page.get_by_label("日记和梦境里不要署我的名").check()
                        await page.get_by_role("button", name="保存偏好").click()
                        await expect(page.locator("#notice")).to_contain_text("已保存")
                        await page.screenshot(
                            path=str(OUT / "house-preferences-390.png"), full_page=True
                        )
            await tab(page, "events")
            page.once("dialog", lambda dialog: dialog.accept())
            await page.get_by_role("button", name="撤回投稿").click()
            await expect(page.locator("#notice")).to_contain_text("已撤回")
            await tab(page, "works")
            await expect(page.locator("main")).not_to_contain_text("开瓶的早晨")
            member = False
            await tab(page, "recent")
            await expect(page.locator(".login")).to_be_visible()
            assert await checkapi(page, home + f"/media/{m}/image") in [401, 403]
            await page.screenshot(path=str(OUT / "house-denied-320.png"), full_page=True)
            await browser.close()
        assert not errors, errors
        print(
            "PASS API and headless browser, 3 widths, OAuth mocks, login gating, protected media, member submit/modify, GM approval, withdrawal, restrictions, cross-group/GM denied, post-leave lock",
            counters,
        )
        await c.runtime.close()
        await c.feishu.close()


if __name__ == "__main__":
    asyncio.run(main())
