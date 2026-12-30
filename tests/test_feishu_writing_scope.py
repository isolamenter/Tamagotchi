"""Private analysis, public writing and feedback progress must stay independent."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.repositories.feishu_records import daily_feedback, reaction
from dafeiyu.repositories.house_repo import set_member_policy
from dafeiyu.repositories.reflection_repo import read, write
from tests.helpers import container, fact, make_config
from tests.test_campaigns import CHAT, NAME, TENANT, click
from tests.test_daily_life import result
from tests.test_publication import DAY, EVENING
from tests.test_reflection import change


class PublicScopeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "scope.db")
        self.now = EVENING
        self.enterContext(patch("time.time", side_effect=lambda: self.now))
        self.restart()
        self.cid = await self.c.conversation_repo.get_or_create_conversation(CHAT)
        await self.c.system_repo.set_sys_cache("tenant:" + CHAT, TENANT)

    def restart(self, *, linked=False):
        config = make_config(
            self.path,
            FEISHU_TENANT_KEY=TENANT,
            FEISHU_CAMPAIGNS_ENABLED="true",
            HOUSE_URL="https://house.example.invalid",
            DAILY_LIFE_ENABLED="true" if linked else "false",
            LONG_TERM_MODEL="sol",
        )
        with patch("tests.helpers.make_config", return_value=config):
            self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.daily = self.c.services.consolidation
        self.life = self.c.services.daily_life

    async def mixed(self):
        with self.c.db.connect() as conn:
            set_member_policy(conn, self.cid, "alice", no_public=True)
        a = await self.c.message_repo.append_message(
            self.cid, "user", "我喜欢蓝萝卜", sender_open_id="alice", source_message_id="private"
        )
        await self.c.message_repo.append_message(
            self.cid, "assistant", "帮你留好蓝萝卜", source_message_id="echo", parent_id="private"
        )
        b = await self.c.message_repo.append_message(
            self.cid,
            "user",
            "今天吃了面",
            sender_open_id="bob",
            mentions=({"open_id": "alice", "name": "A"},),
            source_message_id="public",
        )
        return a, b

    async def test_default_preserves_facts_then_publishes_only_other_authors(self):
        a, b = await self.mixed()
        self.c.llm.responses.append(
            json.dumps(
                dict(
                    aliases=[],
                    cards=[fact("alice", a, "我喜欢蓝萝卜", "喜欢蓝萝卜", key="爱好")],
                    diary=None,
                )
            )
        )
        self.assertTrue(await self.daily.maybe_consolidate(self.cid, self.now))
        msg = json.loads(self.c.llm.calls[0][-1]["content"])
        self.assertFalse(msg["diary_enabled"])
        self.assertEqual([row["id"] for row in msg["events"]], [a])
        self.assertIsNone(await self.daily.identities.diary(self.cid, DAY))
        self.restart()
        self.now += 10
        self.c.llm.responses.append(
            json.dumps(
                dict(
                    aliases=[],
                    cards=[],
                    diary=dict(
                        text="今天也想吃面。", evidence=[dict(message_id=b, quote="今天吃了面")]
                    ),
                )
            )
        )
        self.assertTrue(await self.daily.maybe_consolidate(self.cid, self.now))
        msg = json.loads(self.c.llm.calls[0][-1]["content"])
        self.assertTrue(msg["diary_enabled"])
        self.assertEqual([row["id"] for row in msg["events"]], [b])
        self.assertNotIn("蓝萝卜", str(msg))
        self.assertTrue(await self.c.memory_repo.subject_cards(self.cid, {"alice"}))
        draft = await self.daily.identities.diary(self.cid, DAY)
        self.assertEqual(draft["text"], "今天也想吃面。")

    async def test_linked_cannot_launder_previous_private_segment_or_assistant_text(self):
        self.restart(linked=True)
        a, b = await self.mixed()
        self.c.llm.responses.append(
            result(
                changes=[change(a, "我喜欢蓝萝卜", summary="蓝萝卜", kind="episode", subject="")],
                cards=[fact("P1", a, "我喜欢蓝萝卜", "喜欢蓝萝卜", key="爱好")],
                materials=dict(
                    diary_candidates=[],
                    dream_candidates=[
                        dict(origin="association", refs=[f"M{a}"], motifs=["蓝萝卜"])
                    ],
                ),
            )
        )
        await self.life.run(self.cid)
        with self.c.db.connect() as conn:
            job = read(conn, f"life_job:{self.cid}")
        self.assertEqual(job["step"], 1)
        self.assertFalse(job["materials"])
        self.assertTrue(job["draft"])
        self.restart(linked=True)
        self.c.llm.responses.extend(
            [
                result(
                    materials=dict(
                        diary_candidates=[
                            dict(
                                kind="shared_moment",
                                human_refs=[f"M{b}"],
                                assistant_refs=[],
                                public_detail="分享一碗面",
                                feeling="饿了",
                                angle="面条",
                            )
                        ],
                        dream_candidates=[],
                    )
                ),
                '{"text":"今天也想吃面。","used":["D1"]}',
            ]
        )
        self.assertTrue(await self.life.run(self.cid))
        self.assertEqual(len(self.c.llm.calls), 2)
        for call in self.c.llm.calls:
            self.assertNotIn("蓝萝卜", str(json.loads(call[-1]["content"])))
        self.assertEqual(
            (await self.daily.identities.diary(self.cid, DAY))["text"], "今天也想吃面。"
        )

    async def test_feedback_ack_is_atomic_and_bound_to_frozen_version(self):
        self.restart(linked=True)
        await self.c.message_repo.append_message(
            self.cid, "user", "聊天", sender_open_id="bob", source_message_id="target"
        )

        def react(uid):
            with self.c.db.connect() as conn:
                reaction(conn, TENANT, dict(uid=uid, mid="target", emoji="SMILE", at=1), True)

        def pending():
            with self.c.db.connect() as conn:
                return daily_feedback(conn, self.cid, self.now)

        react("u1")
        self.c.llm.responses.append("invalid")
        await self.life.run(self.cid)
        self.assertEqual(pending()[0]["people"], 1)
        self.now += self.c.config.reflection["retry_sec"] + 1
        react("u2")
        self.restart(linked=True)
        self.c.llm.responses.append(result())
        await self.life.run(self.cid)
        request = json.loads(self.c.llm.calls[0][-1]["content"])
        (sent,) = request["interactions"]
        self.assertEqual(sent["people"], 1)
        self.assertNotIn("_key", sent)
        self.assertNotIn("u1", str(sent))
        self.assertEqual(pending()[0]["people"], 2)
        self.now += 86400
        await self.c.message_repo.append_message(
            self.cid, "user", "新的一天", sender_open_id="bob", source_message_id="next"
        )
        self.c.llm.responses.append(result())
        await self.life.run(self.cid)
        self.assertFalse(pending())

    async def test_limited_prompt_acknowledges_only_included_versions(self):
        self.restart(linked=True)
        self.c.config.reflection["max_context_chars"] = 16000
        with self.c.db.connect() as conn:
            for idx in range(30):
                token = f"{idx:032x}"
                write(
                    conn,
                    f"campaign:{self.cid}:{token}",
                    dict(
                        id=token,
                        cid=self.cid,
                        kind="vote",
                        title="测试投票",
                        participants=1,
                        result="候选项" * 90 + token,
                        adopted="",
                        scope=["fixture", TENANT],
                        message_id="v" + token,
                        chat_id=CHAT,
                        status="closed",
                        delivery="sent",
                        at=self.now - 60 + idx,
                    ),
                )
        await self.c.message_repo.append_message(
            self.cid, "user", "有新原文", sender_open_id="alice"
        )
        self.c.llm.responses.append(result())
        await self.life.run(self.cid)
        sent = json.loads(self.c.llm.calls[0][-1]["content"])["interactions"]
        with self.c.db.connect() as conn:
            remaining = daily_feedback(conn, self.cid, self.now)
        self.assertTrue(sent)
        self.assertTrue(remaining)
        self.assertEqual(len(sent) + len(remaining), 30)
        self.assertEqual(len({i["result"] for i in sent + remaining}), 30)

    async def test_approved_campaign_is_traceable_without_fake_quotes(self):
        self.restart(linked=True)
        self.now -= 900
        self.c.feishu.send_card = AsyncMock(side_effect=["om_card", "om_diary", "om_dream"])
        campaigns = self.c.services.campaigns
        activity = await campaigns.start(
            self.cid,
            CHAT,
            request_id="review_1",
            kind="naming",
            title="晚起霞光铺",
            options=[],
            deadline=self.now + 600,
        )
        token = activity["id"]
        response = await campaigns.callback(**click(token, at=self.now))
        self.assertEqual(response["toast"]["type"], "info")
        self.now = EVENING
        (candidate,) = (await campaigns.admin(self.cid))[0]["entries"]
        await campaigns.finish(self.cid, token, candidate["id"])
        self.c.llm.responses.append('{"text":"突然想尝一口橘子汽水早晨。","used":["D1"]}')
        self.assertTrue(await self.life.run(self.cid))
        self.assertEqual(len(self.c.llm.calls), 1)
        request = json.loads(self.c.llm.calls[0][-1]["content"])
        self.assertIn(NAME, str(request))
        self.assertNotIn(token, str(request))
        draft = await self.daily.identities.diary(self.cid, DAY)
        guard = draft["publication"]
        self.assertTrue(guard["offered"]["D1"]["creation"].startswith("CN"))
        self.assertFalse(draft["evidence"])
        self.assertFalse(await self.c.message_repo.recent_messages(self.cid, 20))
        for hour in (0, 15):
            self.now = EVENING + hour * 3600
            if hour:
                self.c.llm.responses.append(
                    '{"text":"梦见一瓶橘子汽水早晨。","used":["D1"],"image_prompt":""}'
                )
            self.assertEqual(
                await self.c.services.scheduled.maybe_publish(self.cid, CHAT), (True, True)
            )
        entries = self.c.services.house.repo.book(self.cid, CHAT, "bob")["entries"]
        self.assertEqual({e["kind"] for e in entries}, {"diary", "dream"})
        with self.c.db.connect() as conn:
            for e in entries:
                self.assertEqual(
                    read(conn, f"published_refs:{self.cid}:{e['id']}"),
                    [guard["offered"]["D1"]["creation"]],
                )
        self.now += 1
        await campaigns.member_action(self.cid, "alice", token, "withdraw", "")
        self.assertFalse(await self.c.services.publication.valid(self.cid, guard))
        self.assertFalse(await self.daily.identities.diary(self.cid, DAY))
        self.assertFalse(self.c.services.house.repo.book(self.cid, CHAT, "bob")["entries"])

    async def test_pending_control_pauses_assessment_before_spending_budget(self):
        await self.c.message_repo.append_message(self.cid, "user", "明天吃面", sender_open_id="bob")
        with self.c.db.connect() as conn:
            write(
                conn,
                "inbox:test",
                {
                    "message": {"chat_id": CHAT, "message_type": "text", "message_id": "pending"},
                    "reviewed": False,
                },
            )
        self.assertFalse(await self.daily.maybe_consolidate(self.cid, self.now))
        self.assertFalse(self.c.llm.calls)
        self.restart(linked=True)
        self.assertFalse(await self.life.run(self.cid))
        self.assertFalse(self.c.llm.calls)
        with self.c.db.connect() as conn:
            self.assertFalse(read(conn, f"life_budget:{self.cid}"))
            self.assertFalse(conn.execute("SELECT 1 FROM consolidation_state").fetchone())
            conn.execute("DELETE FROM sys_cache WHERE key='inbox:test'")
        self.c.llm.responses.append(result())
        await self.life.run(self.cid)
        self.assertEqual(len(self.c.llm.calls), 1)

    async def test_decision_rechecks_visibility_after_alias_lookup(self):
        from dafeiyu.integrations.feishu_client import DeliveryRejected

        aliases = self.daily.identities.aliases

        async def withdraw(*args):
            result = await aliases(*args)
            with self.c.db.connect() as conn:
                set_member_policy(conn, self.cid, "alice", no_public=True)
            return result

        with patch.object(self.daily.identities, "aliases", side_effect=withdraw):
            with self.assertRaises(DeliveryRejected):
                await self.daily.identities.decide_conversation(
                    self.cid,
                    self.c.llm,
                    [],
                    [],
                    set(),
                    prompt="核验",
                    expected_revision=0,
                )
        self.assertFalse(self.c.llm.calls)
