"""Card works stay traceable to the consented submission, not a chat quotation."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dafeiyu.domain.reflection import encode
from dafeiyu.repositories.campaign_repo import (
    adopted_works,
    available_work,
    member_work_ids,
    recall_card,
)
from dafeiyu.repositories.creation_repo import public_creations
from dafeiyu.repositories.house_repo import set_member_policy
from dafeiyu.repositories.reflection_repo import read, write
from tests.helpers import container, dialogue_decision, event, make_config
from tests.test_campaigns import CHAT, NAME, TENANT, click
from tests.test_reflection import NOW, select


class AdoptedWorksTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "source.db"
        self.clock = self.enterContext(patch("time.time", return_value=NOW))
        self.config = make_config(
            str(self.path),
            FEISHU_CAMPAIGNS_ENABLED="true",
            FEISHU_TENANT_KEY=TENANT,
            HOUSE_URL="https://member.example.invalid",
        )
        self.restart()
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache(f"tenant:{CHAT}", TENANT)
        self.member = SimpleNamespace(
            identity=(self.cid, CHAT, "bob"), name="小白", group_name="群名"
        )

    async def asyncTearDown(self):
        await asyncio.gather(*tuple(self.c.runtime.background_tasks))

    def restart(self):
        with patch("tests.helpers.make_config", return_value=self.config):
            self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.reflection = self.c.services.reflection
        self.campaigns = self.c.services.campaigns
        self.c.feishu.send_card = AsyncMock()
        self.c.feishu.update_card_message = AsyncMock()

    async def submit(self, num=1, title="霞光铺第一罐朝霞"):
        now = self.clock.return_value
        self.c.feishu.send_card.return_value = f"card-{num}"
        c = await self.campaigns.start(
            self.cid,
            CHAT,
            request_id=f"fixture-{num}",
            kind="naming",
            title=title,
            options=[],
            deadline=now + 600,
        )
        data = click(c["id"], idx=num, at=now, message=f"card-{num}", user="alice")
        response = await self.campaigns.callback(**data)
        self.assertEqual(response["toast"]["type"], "info")
        return c["id"]

    async def approve(self, num=1, title="霞光铺第一罐朝霞"):
        token = await self.submit(num, title)
        self.clock.return_value += 601
        review = next(c for c in await self.campaigns.admin(self.cid) if c["id"] == token)
        approved = await self.campaigns.finish(self.cid, token, review["entries"][0]["id"])
        self.assertEqual(approved["result"], NAME)
        await self.campaigns.flush()
        return token

    async def test_approval_without_chat_or_sol_is_a_group_scoped_anonymous_work(self):
        token = await self.approve()
        self.assertFalse(self.c.llm.calls)
        self.assertFalse(await self.c.message_repo.recent_messages(self.cid, 10))
        with self.c.db.connect() as db:
            (work,) = adopted_works(db, self.cid)
            work_id = work["id"]
            self.assertTrue(work_id.startswith("CN"))
            self.assertTrue(available_work(db, self.cid, work_id))
            self.assertEqual(member_work_ids(db, self.cid, "alice"), {work_id})
            self.assertFalse(member_work_ids(db, self.cid, "bob"))
            self.assertEqual(work["evidence"], [])
            self.assertFalse(read(db, f"creations:{self.cid}"))
            self.assertFalse(list(adopted_works(db, self.cid, scope=["another-app", TENANT])))
        book = await self.c.services.house.book(self.member)
        self.assertIn(NAME, str(book["works"]))
        self.assertNotIn("alice", str(book))
        self.assertIsNone(await self.reflection.candidates(self.cid, {"bob"}, "大家早"))
        self.clock.return_value += 30 * 86400
        self.restart()
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        await self.c.system_repo.set_sys_cache("tenant:other", TENANT)
        self.assertIsNone(await self.reflection.candidates(other, {"bob"}, NAME))
        hints = await self.reflection.candidates(self.cid, {"bob"}, NAME + "还卖吗")
        self.assertEqual(list(hints.items), [work_id])
        self.assertNotIn("alice", str(hints.payload()))
        self.assertNotIn(token, str(hints.payload()))
        self.c.llm.decision_responses.append(select(dialogue_decision(), work_id))
        # Chat omitted its source, but Decision supplied the card to the writer.
        self.c.llm.responses.append(
            encode(dict(reply_mode="normal", reply="这瓶早晨保质期只有十分钟", used_intentions=[]))
        )
        await self.c.services.reply.handle_message_event(
            event("@_bot " + NAME + "还卖吗", sender="bob")
        )
        self.assertIn("本群共同虚构的设定", str(self.c.llm.chat_calls[-1]))
        self.assertIn("霞光铺第一罐朝霞", str(self.c.llm.chat_calls[-1]))
        history = await self.c.message_repo.recent_messages(self.cid, 10)
        self.assertEqual(history[-1]["role"], "assistant")
        with self.c.db.connect() as db:
            self.assertIn(work_id, read(db, f"published_refs:{self.cid}:{history[-1]['id']}"))
        self.c.feishu.send_card.side_effect = ["om_diary", "om_dream"]
        for source in ("diary", "dream"):
            await self.c.services.delivery.send(
                self.cid, CHAT, "汽水味的霞光", source=source, refs=(work_id,), as_card=True
            )
        before = (await self.c.services.house.book(self.member))["entries"]
        self.assertEqual({e["kind"] for e in before}, {"dream", "diary"})
        await self.campaigns.member_action(self.cid, "alice", token, "withdraw", "")
        self.restart()
        self.assertFalse((await self.c.services.house.book(self.member))["entries"])
        self.assertIsNone(await self.reflection.candidates(self.cid, {"bob"}, NAME))
        self.assertNotIn(NAME, str((await self.c.services.house.book(self.member))["works"]))
        self.assertFalse(
            any(
                m["role"] == "assistant"
                for m in await self.c.message_repo.recent_messages(self.cid, 10)
            )
        )
        with self.assertRaises(ValueError):
            await self.reflection.record(self.cid, (work_id,), "uncertain", version=hints.version)

    async def test_public_name_resolution_does_not_publish_private_notes(self):
        await self.approve()
        self.config = replace(
            self.config,
            long_term_model="sol",
            reflection={**self.config.reflection, "daily_life": True, "use_in_chat": False},
        )
        self.restart()
        with self.c.db.connect() as db:
            write(
                db,
                f"reflection:{self.cid}",
                dict(
                    version=5,
                    until=0,
                    items=[
                        dict(
                            kind="preference",
                            subject="bob",
                            effect="绝密感想",
                            expires=0,
                            id="r1",
                            start=0,
                            cue="霞光铺",
                            stop="明确撤回后停止",
                        )
                    ],
                ),
            )
        hints = await self.reflection.candidates(self.cid, {"bob"}, "霞光铺第一罐朝霞叫什么？")
        self.assertIsNotNone(hints)
        self.assertNotIn("绝密感想", str(hints.payload()))
        self.assertFalse(any(not key.startswith("CN") for key in hints.items))
        self.assertIn(NAME, str(hints.payload()))
        self.assertIsNone(await self.reflection.candidates(self.cid, {"bob"}, "早"))
        self.config.reflection["use_in_chat"] = True
        hints = await self.reflection.candidates(self.cid, {"bob"}, NAME)
        self.assertIn(NAME, str(hints.payload()))

    async def test_unapproved_same_name_and_card_recalled_while_in_use(self):
        token = await self.submit()
        self.assertIsNone(await self.reflection.candidates(self.cid, {"bob"}, NAME))
        self.clock.return_value += 601
        (review,) = await self.campaigns.admin(self.cid)
        await self.campaigns.finish(self.cid, token, review["entries"][0]["id"])
        await self.approve(2, "晚霞铺第三瓶")
        hints = await self.reflection.candidates(self.cid, {"bob"}, NAME)
        self.assertEqual(len(hints.items), 2)
        self.assertTrue(all("澄清" in i["effect"] for i in hints.items.values()))
        with self.c.db.connect() as db:
            recall_card(db, self.cid, "card-1")
        hints = await self.reflection.candidates(self.cid, {"bob"}, NAME)
        self.assertEqual(len(hints.items), 1)
        self.assertIn("晚霞铺第三瓶", str(hints.payload()))
        key = next(iter(hints.items))
        hints.select(dict(reviewed=True, use=[key], dismiss=[]))
        with self.c.db.connect() as db:
            recall_card(db, self.cid, "card-2")
        self.assertEqual(await self.reflection.resolve(self.cid, hints, {"bob"}), ("", ()))

    async def test_restricted_name_stays_out_of_publications_and_pending_control_pauses_house(self):
        await self.approve()
        with self.c.db.connect() as db:
            (item,) = public_creations(db, self.cid, NOW + 610)
            self.assertEqual(item["title"], NAME)
            self.assertEqual(item["refs"], [])
            self.assertNotIn("alice", str(item))
            set_member_policy(db, self.cid, "alice", no_public=True)
            self.assertFalse(public_creations(db, self.cid, NOW + 610))
            write(db, "inbox:pending", {"message": {"chat_id": CHAT, "message_type": "text"}})
        self.assertIsNone(await self.reflection.candidates(self.cid, {"bob"}, NAME))
        self.assertNotIn(NAME, str(await self.c.services.house.book(self.member)))

    async def test_house_identity_protects_first_time_users_without_chat_history(self):
        await self.c.message_repo.append_message(
            self.cid, "assistant", "小白和彩虹", source="diary", source_message_id="published"
        )
        self.assertTrue((await self.c.services.house.book(self.member))["entries"])
        await self.c.services.house.update(
            SimpleNamespace(identity=self.member.identity, cid=self.cid, name="小白"),
            dict(version=0, no_credit=True, no_followup=False, no_public=False),
        )
        self.assertFalse((await self.c.services.house.book(self.member))["entries"])

    async def test_metrics_distinguish_actual_clicks_from_people_and_delivery_attempts(self):
        with self.assertLogs("dafeiyu.metrics", level="INFO") as log:
            token = await self.submit()
            await self.campaigns.callback(**click(token, idx=1, message="card-1", at=NOW))
            await self.campaigns.callback(
                **click(token, idx=2, entry="改名", message="card-1", at=NOW)
            )
        self.assertIn("ms=", str(log.output))
        for hidden in ("alice", NAME, token, "改名", "never-persist"):
            self.assertNotIn(hidden, str(log.output))
        self.c.feishu.update_card_message.side_effect = TimeoutError()
        await self.campaigns.flush()
        self.clock.return_value += 16
        self.restart()
        await self.campaigns.flush()
        (metrics,) = await self.campaigns.metrics(self.cid)
        self.assertEqual(
            metrics,
            dict(
                id=token,
                kind="naming",
                participants=1,
                accepted_callbacks=2,
                group_messages=1,
                unconfirmed=0,
                card_updates=1,
                update_failures=1,
            ),
        )
        self.assertNotIn("alice", json.dumps(metrics))
