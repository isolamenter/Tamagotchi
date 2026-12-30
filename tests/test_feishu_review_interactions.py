"""Offline review replays. Run from the repository root with PYTHONPATH=$PWD."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.domain.reflection import encode
from dafeiyu.repositories.creation_repo import mark_published
from dafeiyu.repositories.reflection_repo import read, write
from tests import test_creations
from tests.helpers import container, dialogue_decision, event, make_config
from tests.test_campaigns import CHAT, TENANT, click
from tests.test_reflection import NOW, select


class TestInteractionReview(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        # Wait for background acknowledgements and sticker selection before
        # the temporary WAL directory is removed.
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "review.db"
        self.config = make_config(
            str(self.path),
            FEISHU_TENANT_KEY=TENANT,
            FEISHU_CAMPAIGNS_ENABLED="true",
            HOUSE_URL="https://house.example.invalid",
            LONG_TERM_MODEL="fixture-sol",
            DAILY_LIFE_ENABLED="true",
        )
        self.clock = self.enterContext(patch("time.time", return_value=NOW))
        self.c = self.restart()
        self.s = self.c.services.reflection
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)

    def restart(self):
        with patch("tests.helpers.make_config", return_value=self.config):
            app = container(self.path)
        self.addAsyncCleanup(app.runtime.close)
        app.feishu.send_card = AsyncMock(return_value="om_card")
        app.feishu.update_card_message = AsyncMock()
        return app

    async def start_campaign(self, kind):
        service = self.c.services.campaigns
        campaign = await service.start(
            self.cid,
            CHAT,
            request_id="fixture-001",
            kind=kind,
            title="晚起霞光铺",
            options=["桃子", "柠檬"] if kind == "vote" else [],
            deadline=NOW + 600,
        )
        self.assertEqual(campaign["delivery"], "sent")
        action = "vote" if kind == "vote" else "submit"
        receipt = await service.callback(**click(campaign["id"], op=action, at=NOW))
        self.assertEqual(receipt["toast"]["type"], "info")
        return campaign["id"]

    async def test_verification_during_restart_preserves_vote_deadline(self):
        token = await self.start_campaign("vote")
        self.clock.return_value = NOW + 601
        app = self.restart()
        campaigns = app.services.campaigns
        self.assertIn((self.cid, token), campaigns.repo.due())
        checking, resume = asyncio.Event(), asyncio.Event()

        async def membership(chat):
            checking.set()
            await resume.wait()
            return True

        app.feishu.is_in_chat = membership
        verifying = asyncio.create_task(app.services.events.verify(startup=True))
        try:
            await asyncio.wait_for(checking.wait(), 2)
            self.assertFalse(await app.conversation_repo.is_active_group(self.cid))
            await campaigns.flush()
        finally:
            resume.set()
            await verifying
        self.assertTrue(await app.conversation_repo.is_active_group(self.cid))
        self.clock.return_value += 300
        await campaigns.flush()
        # The list API itself advances deadlines, so inspect persistence directly.
        with app.db.connect() as conn:
            saved = read(conn, f"campaign:{self.cid}:{token}")
        self.assertEqual(
            (saved["status"], app.feishu.update_card_message.await_count),
            ("closed", 1),
            "A temporary membership check must not discard the pending card refresh",
        )

    async def test_withdrawing_adopted_name_preserves_unrelated_diary(self):
        token = await self.start_campaign("naming")
        service = self.c.services.campaigns
        self.clock.return_value = NOW + 600
        (review,) = await service.admin(self.cid)
        accepted = await service.finish(self.cid, token, review["entries"][0]["id"])
        self.assertTrue(accepted["result"])
        source = await self.c.message_repo.append_message(
            self.cid,
            "user",
            "周三吃面",
            sender_open_id="bob",
            source_message_id="om_food",
            ts=NOW + 650,
        )
        mid = await self.c.message_repo.append_message(
            self.cid,
            "assistant",
            "今天好想吃面",
            source="diary",
            source_message_id="om_noodle",
            ts=NOW + 700,
        )
        with self.c.db.connect() as conn:
            write(conn, f"published_refs:{self.cid}:{mid}", [source])
        await self.c.system_repo.set_sys_cache(f"publication_status:{self.cid}:om_noodle", "sent")
        self.clock.return_value = NOW + 730
        house = self.c.services.house.repo
        before = house.book(self.cid, CHAT, "bob")["entries"]
        self.assertEqual([entry["id"] for entry in before], [mid])
        await service.member_action(self.cid, "alice", token, "withdraw", "")
        self.assertFalse((await service.admin(self.cid))[0]["result"])
        after = house.book(self.cid, CHAT, "bob")["entries"]
        self.assertEqual(
            after, before, "Bob's independent diary has no references to Alice's entry"
        )

    async def test_conversation_does_not_unpublish_work_from_dream(self):
        item = await test_creations.CreationTests.seed(self, shared=True)
        mid = await self.c.message_repo.append_message(
            self.cid,
            "assistant",
            "昨晚我又去了晚起霞光铺。",
            source="dream",
            source_message_id="om_first",
        )
        with self.c.db.connect() as conn:
            mark_published(conn, self.cid, [item["id"]], mid, NOW)
        house = self.c.services.house.repo
        before = house.book(self.cid, CHAT, "alice")["works"]
        self.assertEqual([work["title"] for work in before], [item["title"]])
        self.c.llm.decision_responses.append(select(dialogue_decision(), item["id"]))
        self.c.llm.responses.append(
            encode(dict(reply_mode="normal", reply="霞光铺开着呢", used_intentions=[item["id"]]))
        )
        await self.c.services.reply.handle_message_event(event("霞光铺还开吗", sender="bob"))
        self.assertIn(("reply", "message-1", "霞光铺开着呢"), self.c.feishu.calls)
        after = house.book(self.cid, CHAT, "alice")["works"]
        self.assertEqual(after, before, "A later reply cannot revoke an already published work")


if __name__ == "__main__":
    unittest.main()
