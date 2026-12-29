from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dafeiyu.domain.consolidation import DiaryNotReady
from dafeiyu.domain.publication import Materials, merge_materials
from dafeiyu.repositories.publication_repo import save_materials
from dafeiyu.repositories.reflection_repo import read, write
from tests.helpers import container, make_config

DAY = "2026-12-28"
MORNING = "2026-12-29"
EVENING = datetime(2026, 12, 28, 11, tzinfo=UTC).timestamp()
DIARY = '{"text":"太阳寄存久了会不会凉？","used":["D1"]}'
DREAM = '{"text":"梦见我在云端开了间寄存朝霞的小铺。","used":["D1"],"image_prompt":"云端的小铺，一罐橘色朝霞"}'
EMPTY = '{"text":"","used":[]}'


def proposal(assistant, human):
    return Materials(
        diary_candidates=[
            dict(
                kind="shared_moment",
                human_refs=[f"M{human}"],
                assistant_refs=[f"M{assistant}"],
                public_detail="有人接住了寄存日出的玩笑",
                feeling="意外",
                angle="太阳放凉了",
            )
        ],
        dream_candidates=[
            dict(
                origin="association",
                refs=[f"M{assistant}", f"M{human}"],
                motifs=["寄存朝霞"],
            )
        ],
    )


class PublicWritingFixture(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "public.db")
        base = make_config(self.path)
        self.config = replace(
            base,
            long_term_model="fixture-sol",
            image_model="fixture-image",
            reflection={**base.reflection, "daily_life": True},
        )
        self.now = EVENING
        self.enterContext(patch("time.time", side_effect=lambda: self.now))
        self.restart()
        self.cid = await self.c.conversation_repo.get_or_create_conversation("public-group")
        self.events = []

    def restart(self):
        with patch("tests.helpers.make_config", return_value=self.config):
            self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.writer = self.c.services.publication
        self.scheduled = self.c.services.scheduled
        self.diary = next(e for e in self.config.scheduled_events if e["kind"] == "diary")
        self.dream = next(e for e in self.config.scheduled_events if e["kind"] == "dream")

    async def add(self, text, speaker="alice", ts=None, **kwargs):
        role = "assistant" if speaker == "assistant" else "user"
        mid = await self.c.message_repo.append_message(
            self.cid,
            role,
            text,
            sender_open_id="" if role == "assistant" else speaker,
            ts=ts or self.now,
            source="direct",
            **kwargs,
        )
        self.events.append(
            dict(
                id=f"M{mid}",
                mid=mid,
                speaker=speaker,
                ts=ts or self.now,
                text=text,
                source="direct",
                diary_eligible=role == "user",
            )
        )
        return mid

    async def snapshot(self):
        await self.add("周末想去山顶看日出，四点得起。PRIVATE_SENTINEL")
        a = await self.add("我能不能把日出寄存一下？", "assistant")
        b = await self.add("那下午两点取。", "bob")
        materials = merge_materials({}, proposal(a, b), self.events, DAY, 8)
        with self.c.db.connect() as conn:
            save_materials(conn, self.cid, DAY, 1, b, materials, self.now)

    def state(self, name):
        with self.c.db.connect() as conn:
            return read(conn, f"{name}:{self.cid}")

    async def publish(self):
        return await self.scheduled.maybe_publish(self.cid, "public-group")

    def payload(self):
        return json.loads(self.c.llm.calls[-1][-1]["content"])

    def save_idea(self):
        with self.c.db.connect() as conn:
            write(
                conn,
                f"creations:{self.cid}",
                {
                    "items": [
                        {
                            "kind": "interest",
                            "id": "C1",
                            "title": "水母证件照",
                            "summary": "想知道水母用什么底色",
                            "aliases": [],
                            "invite_id": "I1",
                            "evidence": [],
                            "expires": self.now + 86400 * 3,
                            "ts": self.now,
                            "revision": 1,
                        }
                    ]
                },
            )


class PublicWritingTests(PublicWritingFixture):
    async def test_material_validation_drops_wrong_day_speaker_scope_and_private_details(self):
        await self.snapshot()
        data = self.state("public_materials")
        self.assertEqual(data["diary_candidates"][0]["refs"], [3, 2])
        self.events[-1]["diary_eligible"] = False
        for prop in (proposal(2, 3), proposal(3, 2), proposal(2, 99), proposal(2, 1)):
            merged = merge_materials({}, prop, self.events, DAY, 8)
            self.assertEqual(merged["diary_candidates"], [])
        dropped = merge_materials(
            data,
            Materials(diary_candidates=[], dream_candidates=[], drop_diary=[1], drop_dream=[1]),
            [],
            DAY,
            8,
        )
        self.assertFalse(any(dropped.values()))

    async def test_chat_retry_independent_then_saved_delivery_rejection_resume(self):
        await self.snapshot()
        self.c.llm.fail = True
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.restart()
        self.c.llm.responses.append(DIARY)
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.now += 60
        self.assertTrue(await self.writer.write_diary(self.cid))
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.assertEqual(len(self.c.llm.calls), 1)
        self.assertNotIn("PRIVATE_SENTINEL", str(self.c.llm.calls))
        self.assertNotIn("bob", str(self.payload()))
        self.c.feishu.fail = "card"
        self.assertEqual(await self.publish(), (True, False))
        self.restart()
        self.now += 60
        self.assertEqual(await self.publish(), (True, True))
        self.assertFalse(self.c.llm.calls)
        self.now = EVENING + 15 * 3600
        self.c.llm.responses.append(DREAM)
        self.assertEqual(await self.publish(), (True, True))
        self.assertTrue(self.payload()["diary_delivered"])

    async def test_manual_morning_isolated_after_trip_cancel_independent_of_unsent_diary(self):
        await self.snapshot()
        await self.add("周末不去了，也别再问我这事啦。")
        await self.add("今晚月亮好圆呀。NIGHT_SENTINEL", "bob")
        self.now += 15 * 3600
        self.c.llm.responses.append(DREAM)
        self.c.llm.generate_image = AsyncMock(return_value=b"fixture")
        self.c.services.autonomous.prepare_reply = AsyncMock(side_effect=AssertionError)
        await self.scheduled.speak(self.cid, "public-group", self.dream, MORNING, mark_date=False)
        self.c.services.autonomous.prepare_reply.assert_not_awaited()
        data = self.payload()
        self.assertFalse(data["diary_delivered"])
        self.assertIn("寄存朝霞", str(data))
        self.assertIn("月亮", str(data))
        self.assertNotIn("SENTINEL", str(data))
        self.assertNotIn("四点", str(data))
        self.c.llm.generate_image.assert_awaited_once_with("云端的小铺，一罐橘色朝霞")
        self.assertEqual(self.state("public_materials")["until"], 3)

    async def test_restriction_during_chat_and_after_persisting_a_dream(self):
        await self.snapshot()

        async def revoke(*args, **kwargs):
            await self.add("别把这个玩笑写进日记里了。", "bob")
            return DIARY

        with patch.object(self.c.llm, "chat_json", side_effect=revoke):
            self.assertFalse(await self.writer.write_diary(self.cid))
        self.assertFalse(self.state("daily_diary"))
        self.now += 15 * 3600
        self.c.llm.responses.append(DREAM)
        self.c.llm.generate_image = AsyncMock(return_value=b"image")
        self.c.feishu.fail = "card"
        self.assertEqual(await self.publish(), (True, False))
        self.assertEqual(
            (await self.scheduled._load(self.cid, "dream", MORNING))["image_key"], "image-key"
        )
        await self.add("这个梗整个都别再提了，包括梦。", "bob")
        self.restart()
        self.now += 61
        self.assertEqual(await self.publish(), (True, False))
        saved = await self.scheduled._load(self.cid, "dream", MORNING)
        self.assertEqual(saved["status"], "skipped")
        self.assertNotIn("text", saved)
        self.assertNotIn("image_key", saved)
        self.assertFalse(self.c.llm.calls or self.c.feishu.calls)

    async def test_late_whole_topic_rejection_still_allows_free_fantasy(self):
        await self.snapshot()
        await self.add("这个梗都别提了。", "bob")
        self.now += 15 * 3600
        self.c.llm.responses.append('{"text":"梦见一朵花在唱歌","used":[],"image_prompt":""}')
        self.assertEqual(await self.publish(), (True, True))
        self.assertEqual(self.payload()["materials"], [])
        self.assertNotIn("寄存", str(self.payload()))

    async def test_empty_day_one_self_report_then_no_repetition(self):
        self.save_idea()
        self.assertFalse(await self.writer.write_diary(self.cid))
        with self.c.db.connect() as conn:
            save_materials(conn, self.cid, DAY, 1, 0, {}, self.now)
        self.c.llm.responses.append('{"text":"突然好奇水母的证件照应该用什么底色。","used":["D1"]}')
        self.assertTrue(await self.writer.write_diary(self.cid))
        self.assertFalse(self.state("daily_diary")["evidence"])
        self.assertEqual(await self.publish(), (True, True))
        self.assertGreater(self.state("creation_marks")["published"]["C1"]["sent"], 0)
        self.now += 86400
        with self.c.db.connect() as conn:
            save_materials(conn, self.cid, MORNING, 2, 1, {}, self.now)
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.assertEqual(len(self.c.llm.calls), 1)

    async def test_last_segment_rejection_preserves_unrelated_idea_and_prior_dream(self):
        self.save_idea()
        await self.c.message_repo.append_message(
            self.cid,
            "assistant",
            "我梦见了水母证件照",
            source="dream",
            source_message_id="delivered",
            ts=EVENING - 3600,
        )
        a = await self.add("我能不能把日出寄存一下？", "assistant")
        b = await self.add("那下午两点取。", "bob")
        materials = merge_materials({}, proposal(a, b), self.events, DAY, 8)
        stop = await self.add("这件事别写进日记，也不要拿去做梦。", "bob")
        # Sol misses the restriction and proposes no removals.
        merged = merge_materials(
            materials, Materials(diary_candidates=[], dream_candidates=[]), self.events[-1:], DAY, 8
        )
        with self.c.db.connect() as conn:
            write(
                conn,
                f"public_materials:{self.cid}",
                dict(date="2026-12-27", recent=[dict(creation="", theme="旧话题")]),
            )
            save_materials(conn, self.cid, DAY, 1, stop, merged, self.now)
        snapshot = self.state("public_materials")
        self.assertFalse(snapshot["diary_candidates"] or snapshot["dream_candidates"])
        self.assertEqual(snapshot["recent"][0]["theme"], "旧话题")
        self.c.llm.responses.append('{"text":"忽然好奇水母的证件照会是什么颜色。","used":["D1"]}')
        self.assertTrue(await self.writer.write_diary(self.cid))
        self.assertIn("水母证件照", str(self.payload()))
        self.assertNotIn("寄存", str(self.payload()))
        self.now += 86400
        with self.c.db.connect() as conn:
            save_materials(conn, self.cid, MORNING, 2, stop, {}, self.now)
        self.restart()
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.now += 15 * 3600
        self.c.llm.responses.append('{"text":"梦见一颗星星","used":[],"image_prompt":""}')
        self.assertEqual(await self.publish(), (True, True))
        self.assertIn("我梦见了水母证件照", self.payload()["recent"])
        self.assertNotIn("寄存", str(self.payload()))

    async def test_diary_only_restriction_does_not_block_an_independent_dream(self):
        a = await self.add("能不能寄存日出？", "assistant")
        b = await self.add("我也想寄存。")
        stop = await self.add("别把这个写进日记。")
        merged = merge_materials({}, proposal(a, b), self.events, DAY, 8)
        with self.c.db.connect() as conn:
            save_materials(conn, self.cid, DAY, 1, stop, merged, self.now)
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.now += 15 * 3600
        self.c.llm.responses.append(DREAM)
        self.assertEqual(await self.publish(), (True, True))
        self.assertIn("寄存朝霞", str(self.payload()))

    async def test_skip_and_invalid_source_ids_never_publish(self):
        await self.snapshot()
        self.c.llm.responses.extend(['{"text":"杜撰","used":["D999"]}', EMPTY])
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.now += 61
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.now += 61
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.assertEqual(len(self.c.llm.calls), 2)
        with self.assertRaises(DiaryNotReady):
            await self.scheduled.speak(self.cid, "public-group", self.diary, DAY)
        self.assertFalse(self.c.feishu.calls)

    async def test_disabling_public_mode_blocks_previously_written_draft(self):
        await self.snapshot()
        self.c.llm.responses.append(DIARY)
        self.assertTrue(await self.writer.write_diary(self.cid))
        self.config = replace(
            self.config, reflection={**self.config.reflection, "use_in_chat": False}
        )
        self.restart()
        with self.assertRaises(DiaryNotReady):
            await self.scheduled.speak(self.cid, "public-group", self.diary, DAY)
        self.assertFalse(self.state("daily_diary")["ready"])
        self.assertFalse(self.c.llm.calls or self.c.feishu.calls)

    async def test_new_direct_input_blocks_images_and_delivery_until_review(self):
        await self.snapshot()
        self.now += 15 * 3600
        self.c.llm.generate_image = AsyncMock(return_value=b"image")

        async def incoming(*args, **kwargs):
            self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
            self.c.runtime.chat_pending_messages[self.cid] = [object()]
            return DREAM

        with patch.object(self.c.llm, "chat_json", side_effect=incoming):
            self.assertEqual(await self.publish(), (True, False))
        self.assertFalse(self.c.feishu.calls)
        self.c.llm.generate_image.assert_not_awaited()
        self.c.runtime.chat_pending_messages.clear()
        await self.add("这个梗请不要再提。", "bob")
        self.now += 61
        self.assertEqual(await self.publish(), (True, False))
        self.assertFalse(self.c.llm.calls or self.c.feishu.calls)
        self.c.llm.generate_image.assert_not_awaited()

    async def test_late_refusal_after_send_guard_cancels_even_manual_send(self):
        await self.snapshot()
        self.c.llm.responses.append(DIARY)
        self.assertTrue(await self.writer.write_diary(self.cid))
        self.assertEqual(self.state("daily_diary")["evidence"], [{"message_id": 3}])
        save = self.scheduled._save

        async def reject(cid, kind, job):
            await save(cid, kind, job)
            if job["status"] == "sending":
                await self.add("不要把这个写进日记。", "bob")

        with (
            patch.object(self.scheduled, "_save", side_effect=reject),
            self.assertRaises(DiaryNotReady),
        ):
            await self.scheduled.speak(self.cid, "public-group", self.diary, DAY)
        self.assertFalse(self.state("daily_diary")["ready"])
        self.assertFalse(self.c.feishu.calls)

    async def test_no_private_dream_art_or_false_diary_claim(self):
        await self.snapshot()
        self.now += 15 * 3600
        self.c.llm.generate_image = AsyncMock(return_value=b"unused")
        self.c.llm.responses.extend(
            [
                '{"text":"昨晚我说过的铺子，梦里开张了。","used":["D1"],"image_prompt":""}',
                '{"text":"梦到朝霞装进罐子。","used":["D1"],"image_prompt":"群友的住址和行程。"}',
            ]
        )
        self.assertEqual(await self.publish(), (True, False))
        self.assertFalse(self.c.feishu.calls)
        self.now += 61
        self.assertEqual(await self.publish(), (True, True))
        self.c.llm.generate_image.assert_not_awaited()
        self.assertEqual([call[0] for call in self.c.feishu.calls], ["card"])

    async def test_oversized_unchecked_input_suppresses_excerpts_and_retry_budget_is_durable(self):
        await self.snapshot()
        await self.add("啊" * 12001 + "不要再提这个话题")
        self.assertFalse(await self.writer.write_diary(self.cid))
        self.assertFalse(self.c.llm.calls)
        self.now += 15 * 3600
        for n in range(4):
            self.restart()
            self.c.llm.responses.append("bad json")
            await self.publish()
            if n < 3:
                self.assertFalse(self.payload()["materials"])
            else:
                self.assertFalse(self.c.llm.calls)
            self.now += 61
