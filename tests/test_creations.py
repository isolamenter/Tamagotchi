import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.domain.creations import (
    WEEK,
    Creations,
    apply_creations,
    creation_view,
    limit_interests,
)
from dafeiyu.domain.daily_life import accept
from dafeiyu.domain.reflection import encode
from dafeiyu.domain.reply import GeneratedReply
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.repositories.creation_repo import load_creations, public_creations, save_creations
from dafeiyu.repositories.daily_life_repo import DailyLifeRepository
from dafeiyu.repositories.reflection_repo import read
from tests.helpers import container, dialogue_decision, event, participation_eval
from tests.test_reflection import NOW, select


def creation(**fields):
    return dict(
        {
            "op": "add",
            "target": "",
            "kind": "wish",
            "origin": "original",
            "title": "水母证件照",
            "summary": "好奇水母证件照用什么底色",
            "aliases": [],
            "invitation": "要给水母证件照选个底色吗？",
            "contribution": "",
            "evidence": [],
        },
        **fields,
    )


def work(mid, quote="晚起霞光铺", **fields):
    return creation(
        kind="work",
        title="晚起霞光铺",
        summary="在铺子里寄存日出",
        aliases=["霞光铺"],
        origin="collaboration",
        invitation="",
        contribution="naming",
        evidence=[dict(message=f"M{mid}", quote=quote)],
        **fields,
    )


def changes(*items):
    return Creations.model_validate(dict(changes=list(items)))


def invite(item, **kwargs):
    return select(
        participation_eval(
            action="invite", reason="轻松空隙", topic="水母", open_topic=1, **kwargs
        ),
        item["invite_id"],
    )


class CreationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = str(Path(root.name) / "group.db")
        self.chat = "chat-fixture"
        self.restart()
        self.cid = await self.c.conversation_repo.get_or_create_conversation(self.chat)
        self.clock = patch("time.time", return_value=NOW)
        self.time = self.clock.start()
        self.addCleanup(self.clock.stop)

    def restart(self):
        self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.s = self.c.services.reflection
        self.s.config = replace(self.c.config, long_term_model="sol")
        self.s.config.reflection["daily_life"] = True
        self.auto = self.c.services.autonomous
        self.auto.config = self.s.config
        self.auto.scheduled.maybe_publish = AsyncMock(return_value=(False, False))

    async def seed(self, shared=False):
        text = "给小铺起名叫晚起霞光铺吧"
        ts = NOW - 500
        mid = await self.c.message_repo.append_message(
            self.cid, "user", text, ts=ts, sender_open_id="alice"
        )
        repo = DailyLifeRepository(self.c.db)
        day = "2026-12-29"
        job = repo.begin(self.cid, day, NOW, True, self.s.config)
        raw = encode(
            dict(
                changes=[],
                aliases=[],
                cards=[],
                creations=changes(work(mid) if shared else creation()).model_dump(),
                materials=dict(diary_candidates=[], dream_candidates=[]),
            )
        )
        src = dict(
            id=f"M{mid}", mid=mid, text=text, ts=ts, speaker="P1", reflect=True, source="direct"
        )
        accept(raw, job, [src], [], [], {"P1": "alice"}, 8)
        repo.checkpoint(job, True, NOW, day)
        return job["creations"][0]

    async def observe(self, text):
        return await self.c.message_repo.append_message(
            self.cid,
            "user",
            text,
            sender_open_id="bob",
            is_observer=True,
            source="observer",
            ts=self.time.return_value - 1,
        )

    def saved(self):
        with self.c.db.connect() as conn:
            return load_creations(conn, self.cid, self.time.return_value)

    def test_original_is_bounded_and_does_not_acquire_human_evidence(self):
        draft = apply_creations(changes(creation()), [], [], {}, NOW)
        self.assertEqual(draft[0]["evidence"], [])
        self.assertEqual(creation_view(draft, "水母", NOW + WEEK), [])
        refs = [dict(message="M1", quote="水母")]
        for change in [
            creation(title="海底月亮"),
            creation(evidence=refs),
            creation(kind="work", invitation=""),
            creation(op="revise", target=draft[0]["id"]),
        ]:
            with self.assertRaises(ValueError):
                apply_creations(changes(change), draft, [], {}, NOW)
        observations = [dict(kind="self", ts=NOW - i - 1, id=str(i)) for i in range(3)]
        kept, ideas = limit_interests(observations, draft)
        self.assertEqual(len(kept) + len(ideas), 3)

    def test_contribution_requires_local_new_human_quote(self):
        src = dict(id="M1", mid=1, speaker="P1", ts=NOW, text="晚起霞光铺", source="observer")
        for change, row in [
            (work(2), src),
            (work(1), dict(src, historical=True)),
            (work(1), dict(src, source="manual")),
            (work(1), dict(src, speaker="assistant")),
            (work(1, "好呀"), dict(src, text="好呀")),
            (work(1, "晚起霞光铺"), dict(src, text="没听过")),
        ]:
            with self.assertRaises(ValueError):
                apply_creations(changes(change), [], [row], {"P1": "alice"}, NOW)

    async def test_cold_work_lookup_stays_local_and_fictional(self):
        item = await self.seed(shared=True)
        self.time.return_value += WEEK * 4
        other = await self.c.conversation_repo.get_or_create_conversation("elsewhere")
        self.assertIsNone(await self.s.candidates(other, {"alice"}, "霞光铺"))
        self.assertIsNone(await self.s.candidates(self.cid, {"alice"}, "晚上好"))
        self.c.llm.decision_responses.append(select(dialogue_decision(), item["id"]))
        self.c.llm.responses.append(
            encode(dict(reply_mode="normal", reply="开着呢", used_intentions=[item["id"]]))
        )
        await self.c.services.reply.handle_message_event(event("霞光铺还开吗", sender="bob"))
        self.assertIn("本群共同虚构的设定：在铺子里寄存日出", encode(self.c.llm.chat_calls[-1]))
        self.assertEqual(self.saved()[0]["published"]["revision"], 1)
        self.s.config.reflection["use_in_chat"] = False
        self.assertIsNone(await self.s.candidates(self.cid, {"alice"}, "霞光铺"))

    async def test_new_evidence_limits_and_atomic_withdrawal(self):
        item = await self.seed(shared=True)
        mid = await self.observe("别再提霞光铺了")
        hints = await self.s.candidates(self.cid, {"bob"}, "霞光铺")
        hints.select(dict(reviewed=True, use=[], dismiss=[dict(id=item["id"], message=str(mid))]))
        with patch("dafeiyu.repositories.creation_repo.write", side_effect=RuntimeError):
            self.assertEqual(await self.s.resolve(self.cid, hints, set()), ("", ()))
        self.assertTrue(self.saved())
        again = await self.s.candidates(self.cid, {"bob"}, "霞光铺")
        self.assertIn(str(mid), again.updates[""])
        await self.s.resolve(self.cid, hints, set())
        with self.c.db.connect() as conn:
            save_creations(conn, self.cid, [item], mid, NOW)
            self.assertEqual(public_creations(conn, self.cid, NOW), [])
        self.assertEqual(self.saved(), [])

    async def test_invite_is_never_offered_to_fast_direct_or_emergency(self):
        item = await self.seed()
        self.assertFalse(await self.auto.maybe_interject(self.cid, self.chat))
        self.assertFalse(self.c.llm.calls)
        hints = await self.s.candidates(self.cid, {"alice"}, "随便聊聊")
        self.assertNotIn(item["invite_id"], hints.items)
        mid = await self.observe("给活动取名吧")
        rows = await self.c.message_repo.recent_messages(self.cid, 15)
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        self.c.llm.responses.append(participation_eval(action="silent"))
        await self.auto._decide_participation(self.cid, rows, state, NOW, {mid}, fast=True)
        self.assertNotIn(item["invite_id"], encode(self.c.llm.calls[-1]))
        await self.observe("线上故障，紧急求助")
        self.c.llm.responses.append(invite(item))
        self.assertFalse(await self.auto.maybe_interject(self.cid, self.chat))
        self.assertNotIn(item["invite_id"], encode(self.c.llm.calls[-1]))
        self.assertFalse(self.c.feishu.calls)
        await self.observe("x" * 1201)
        self.assertIsNone(await self.s.candidates(self.cid, {"alice"}, invite=True))

    async def test_invitation_survives_restart_and_rewrite(self):
        item = await self.seed()
        await self.observe("给活动取个有趣的名字吧")
        self.c.llm.responses.extend(
            [invite(item), GeneratedReply.wrap_plain_text("水母用什么底色？")]
        )
        self.assertTrue(await self.auto.maybe_interject(self.cid, self.chat))
        self.assertEqual(self.c.feishu.calls, [("text", self.chat, "水母用什么底色？")])
        self.assertNotIn("活动", encode(self.c.llm.chat_calls[-1]))
        self.restart()
        self.time.return_value += 300
        text = "水母的照片很有趣"
        mid = await self.observe(text)
        source = dict(id=f"M{mid}", mid=mid, speaker="P1", text=text, ts=NOW + 299)
        proposal = creation(
            op="revise",
            origin="association",
            target=item["id"],
            title="水母的照片",
            invitation="水母拍照用什么背景呀？",
            evidence=[dict(message=source["id"], quote=text)],
        )
        edited = apply_creations(
            changes(proposal), [item], [source], {"P1": "bob"}, self.time.return_value
        )
        self.assertEqual(edited[0]["invite_id"], item["invite_id"])
        with self.c.db.connect() as conn:
            save_creations(conn, self.cid, edited, mid, self.time.return_value)
            self.assertNotIn("invitation", public_creations(conn, self.cid, NOW)[0])
        self.assertIn("sent", self.saved()[0]["outcome"])
        hints = await self.s.candidates(self.cid, {"bob"}, invite=True)
        self.assertNotIn(item["invite_id"], hints.items)

    async def test_scoped_publication_limit_and_explicit_stop_are_distinct(self):
        item = await self.seed(shared=True)
        for text, allowed in [
            ("别在日记里写霞光铺", True),
            ("别再提霞光铺了", False),
        ]:
            await self.observe(text)
            hints = await self.s.candidates(self.cid, {"bob"}, "霞光铺")
            hints.select(dict(reviewed=True, use=[item["id"]], dismiss=[]))
            note, _ = await self.s.resolve(self.cid, hints, set())
            self.assertEqual(bool(note), allowed)
            self.assertEqual(bool(self.saved()), allowed)

    async def test_daily_version_change_before_send_blocks_invitation(self):
        item = await self.seed()
        await self.observe("周末活动缺个好名字")
        self.c.llm.responses.extend([invite(item), GeneratedReply.wrap_plain_text("选个底色？")])
        original = self.auto._prepare_interjection

        async def new_version(*args, **kwargs):
            reply = await original(*args, **kwargs)
            self.assertEqual(reply[0].reflection_version, 1)
            repo = DailyLifeRepository(self.c.db)
            day = "2026-12-30"
            job = repo.begin(self.cid, day, NOW + 86400, True, self.s.config)
            repo.checkpoint(job, True, NOW + 86400, day)
            return reply

        self.auto._prepare_interjection = new_version
        with self.assertRaisesRegex(ValueError, "version"):
            await self.auto.maybe_interject(self.cid, self.chat)
        self.assertFalse(self.c.feishu.calls)
        self.assertIsNone(self.saved()[0]["outcome"])

    async def test_rejection_releases_but_missing_receipt_seals(self):
        item = await self.seed()
        await self.observe("接龙玩起来")
        self.c.llm.responses.extend([invite(item), GeneratedReply.wrap_plain_text("选个底色？")])
        self.c.feishu.fail = "text"
        with self.assertRaises(DeliveryRejected):
            await self.auto.maybe_interject(self.cid, self.chat)
        self.assertIsNone(self.saved()[0]["outcome"])
        self.time.return_value += 100
        await self.observe("聊点轻松的")
        self.c.feishu.send_text = AsyncMock(return_value="")
        self.c.llm.responses.extend([invite(item), GeneratedReply.wrap_plain_text("选个底色？")])
        with self.assertRaises(RuntimeError):
            await self.auto.maybe_interject(self.cid, self.chat)
        self.assertEqual(self.saved()[0]["outcome"], "uncertain")
        self.restart()
        hints = await self.s.candidates(self.cid, {"alice"}, invite=True)
        self.assertNotIn(item["invite_id"], hints.items)

    async def test_new_input_or_disabled_link_blocks_prepared_invitation(self):
        item = await self.seed()
        label = item["invite_id"]
        await self.observe("别聊这个了")
        with self.assertRaises(ValueError):
            await self.s.record(self.cid, (label,), "uncertain", version=1)
        self.s.config.reflection["use_in_chat"] = False
        with self.assertRaises(ValueError):
            await self.s.record(self.cid, (label,), "uncertain", version=1)
        with self.c.db.connect() as conn:
            self.assertEqual(read(conn, f"creation_marks:{self.cid}"), {})
