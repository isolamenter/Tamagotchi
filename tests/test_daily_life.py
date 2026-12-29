"""Joint-cycle integration tests use synthetic group messages and a temporary schema-3 DB."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from dafeiyu.domain.daily_life import SCHEMA
from dafeiyu.domain.reflection import encode
from dafeiyu.integrations.llm_client import _normalize_strict_schema
from dafeiyu.repositories.reflection_repo import read, write
from tests.helpers import alias, container, evidence, fact, make_config
from tests.test_publication import DIARY, DREAM, proposal
from tests.test_reflection import DAY, NOW, change


def result(**values):
    return encode(
        {
            "aliases": [],
            "cards": [],
            "changes": [],
            "creations": {"changes": []},
            "materials": {"diary_candidates": [], "dream_candidates": []},
            **values,
        }
    )


class DailyLifeConfigTests(unittest.TestCase):
    def test_environment_overrides_only_the_linkage_switch(self):
        self.assertFalse(make_config(LONG_TERM_MODEL="sol").daily_life_enabled)
        self.assertTrue(
            make_config(LONG_TERM_MODEL="sol", DAILY_LIFE_ENABLED="true").daily_life_enabled
        )
        self.assertFalse(make_config(DAILY_LIFE_ENABLED="true").daily_life_enabled)
        self.assertFalse(
            make_config(LONG_TERM_MODEL="sol", DAILY_LIFE_ENABLED="false").daily_life_enabled
        )
        with self.assertRaisesRegex(ValueError, "DAILY_LIFE_ENABLED"):
            make_config(DAILY_LIFE_ENABLED="typo")


class DailyLifeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "life.db")
        base = make_config(self.path)
        self.assertFalse(replace(base, long_term_model="sol").daily_life_enabled)
        self.cfg = replace(
            base, long_term_model="sol", reflection={**base.reflection, "daily_life": True}
        )
        self.now = NOW
        self.enterContext(patch("time.time", side_effect=lambda: self.now))
        self.restart()
        self.cid = await self.c.conversation_repo.get_or_create_conversation("room")

    def restart(self):
        with patch("tests.helpers.make_config", return_value=self.cfg):
            self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.life = self.c.services.daily_life

    def cache(self, name):
        with self.c.db.connect() as db:
            return read(db, f"{name}:{self.cid}")

    def rows(self, table):
        with self.c.db.connect() as db:
            return [
                dict(r)
                for r in db.execute(f"SELECT * FROM {table} WHERE conversation_id=?", (self.cid,))
            ]

    async def add(self, text="猜谜先提示", uid="ou_alice", **kw):
        return await self.c.message_repo.append_message(
            self.cid,
            "user" if uid else "assistant",
            text,
            sender_open_id=uid,
            ts=kw.pop("ts", self.now - 90),
            **kw,
        )

    def payload(self, i=-1):
        return json.loads(self.c.llm.calls[i][-1]["content"])

    async def run_life(self, *responses):
        self.c.llm.responses.extend(responses)
        await self.life.run(self.cid)

    async def test_one_snapshot_two_public_articles_and_three_text_calls(self):
        first = await self.add("周末我想去山顶看日出，四点得起。", source_message_id="om_PRIVATE")
        bot = await self.add("能不能先把日出寄存一下？", "")
        friend = await self.add("给我也留一份，下午两点取。", "ou_bob", source="observer")
        card = fact("P1", first, "我想去山顶看日出", "计划登山，并未出发", key="出行")
        card.update(profile_category="current_event")
        self.c.llm.responses.extend(
            [result(cards=[card], materials=proposal(bot, friend).model_dump()), DIARY]
        )
        auto = self.c.services.autonomous
        self.assertTrue(await auto.tick_conversation(self.cid, "room"))
        self.assertEqual(len(self.c.llm.calls), 2)
        self.assertEqual(self.rows("consolidation_state")[0]["until_id"], friend)
        self.assertEqual(self.cache("reflection")["until"], friend)
        self.assertEqual(json.loads(self.rows("memories")[0]["subject_ids"]), ["ou_alice"])
        self.assertNotIn("ou_alice", encode(self.payload(0)))
        self.assertNotIn("om_PRIVATE", encode(self.payload(0)))
        self.assertEqual(self.cache("public_materials")["version"], 1)
        await auto._consolidate_and_publish(self.cid, "room")
        await self.add("这次登山不去了，不用再问行程了。", ts=NOW + 7200)
        self.now += 15 * 3600
        self.restart()
        self.c.llm.responses.append(DREAM)
        self.assertTrue(await self.c.services.autonomous.tick_conversation(self.cid, "room"))
        self.assertEqual(len(self.c.llm.calls), 1)
        self.assertTrue(self.payload()["diary_delivered"])
        self.assertIn("寄存朝霞", encode(self.payload()))
        self.assertNotIn("登山", encode(self.payload()))
        self.assertEqual(self.cache("reflection")["until"], friend)

    async def test_two_watermarks_legacy_scope_and_same_day_freeze(self):
        one = await self.add("已完成")
        two = await self.add("只补事实")
        three = await self.add("旧导入", source="imported")
        four = await self.add("两边都要")
        with self.c.db.connect() as db:
            db.execute(
                "INSERT INTO consolidation_state(conversation_id,until_id) VALUES(?,?)",
                (self.cid, one),
            )
            write(
                db,
                f"reflection:{self.cid}",
                dict(until=two, version=7, cycle="2026-12-28", items=[]),
            )
        await self.run_life(result(changes=[change(two, "只补事实")]))
        self.assertFalse(self.rows("memories"))
        self.assertEqual(self.cache("reflection")["version"], 7)
        self.assertEqual(
            [(e["mid"], e["fact"], e["reflect"]) for e in self.payload()["events"]],
            [(two, True, False), (three, True, False), (four, True, True)],
        )
        await self.add("冻结之后")
        self.now += 901
        await self.run_life(result(cards=[fact("P1", two, "只补事实", "补记")]))
        self.assertEqual(self.cache("reflection")["until"], four)
        self.assertEqual(self.rows("memories")[0]["what"], "补记")
        await self.run_life()
        self.assertEqual(len(self.c.llm.calls), 2)

    async def test_independent_offsets_escaping_budget_restart_and_no_partial_commit(self):
        self.cfg.reflection.update(max_calls_per_day=2, max_context_chars=16000)
        text = '"\n' * 10000 + "结尾"
        mid = await self.add(text)
        with self.c.db.connect() as db:
            db.execute(
                "INSERT INTO consolidation_state(conversation_id,next_offset) VALUES(?,?)",
                (self.cid, 3),
            )
        parts = []
        for _ in range(10):
            self.restart()
            await self.run_life(result())
            if not self.c.llm.calls:
                self.now += DAY
                continue
            self.assertLessEqual(sum(len(m["content"]) for m in self.c.llm.calls[0]), 16000)
            event = self.payload()["events"][0]
            self.assertEqual(event["offset"], sum(map(len, parts)))
            self.assertTrue(event["reflect"])
            self.assertEqual(event["fact"], bool(parts))
            parts.append(event["text"])
            if self.payload()["final"]:
                break
            self.assertFalse(self.cache("reflection"))
            self.assertFalse(self.cache("public_materials"))
            self.assertEqual(self.rows("consolidation_state")[0]["next_offset"], 3)
        self.assertEqual("".join(parts), text)
        self.assertEqual(self.cache("reflection")["until"], mid)
        self.assertEqual(self.rows("consolidation_state")[0]["next_offset"], 0)
        self.assertFalse(self.cache("daily_diary"))

    async def test_prior_segment_correction_and_atomic_publish_failure(self):
        self.cfg.consolidation["max_messages"] = 1
        first = await self.add("我是小林，爱喝茶")
        second = await self.add("说错了，我喜欢咖啡")
        await self.run_life(
            result(
                aliases=[alias("P1", "小林", first, "我是小林")],
                cards=[fact("P1", first, "爱喝茶", "爱喝茶", key="饮品")],
            )
        )
        self.assertFalse(self.rows("memories"))
        self.assertFalse(self.rows("identity_aliases"))
        self.assertEqual(self.cache("life_job")["step"], 1)
        fixed = result(
            cards=[fact("P1", second, "我喜欢咖啡", "喜欢咖啡", key="饮品", supersedes=[-1])]
        )
        with patch("dafeiyu.repositories.daily_life_repo.save_materials", side_effect=OSError):
            await self.run_life(fixed)
        self.assertEqual(self.payload()["known_profiles"][0]["id"], -1)
        for table in ("identity_aliases", "memories", "consolidation_state"):
            self.assertFalse(self.rows(table))
        for key in ("creations", "reflection", "public_materials"):
            self.assertFalse(self.cache(key))
        self.assertEqual(self.cache("life_job")["step"], 1)
        self.restart()
        await self.run_life()
        self.assertFalse(self.c.llm.calls)
        self.now += 901
        await self.run_life(fixed)
        self.assertEqual([r["what"] for r in self.rows("memories")], ["喜欢咖啡"])
        self.assertEqual(self.rows("identity_aliases")[0]["alias"], "小林")
        self.assertEqual(self.cache("life_budget")["calls"], 3)

    async def test_late_withdrawal_is_atomic_with_checks_and_wins_over_frozen_revision(self):
        mid = await self.add()
        await self.run_life(result(changes=[change(mid)]))
        self.now += DAY
        key = self.cache("reflection")["items"][0]["id"]
        fresh = await self.add()

        async def during(*args, **kwargs):
            later = await self.add("以后别给提示了")
            service = self.c.services.reflection
            hints = await service.candidates(self.cid, {"ou_alice"})
            hints.select(dict(reviewed=True, use=[], dismiss=[dict(id=key, message=str(later))]))
            with self.c.db.connect() as db:
                db.execute("""CREATE TRIGGER fail_mark BEFORE INSERT ON sys_cache
                              WHEN NEW.key LIKE 'reflection_marks:%'
                              BEGIN SELECT RAISE(ABORT,'test'); END""")
            await service.resolve(self.cid, hints, {"ou_alice"})
            self.assertFalse(self.cache("reflection_checks"))
            with self.c.db.connect() as db:
                db.execute("DROP TRIGGER fail_mark")
            await service.resolve(self.cid, hints, {"ou_alice"})
            self.assertEqual(self.cache("reflection_checks")[key], later)
            return result(changes=[change(fresh, op="revise", target=key)])

        with patch.object(self.c.llm, "chat_json", side_effect=during):
            await self.life.run(self.cid)
        self.assertEqual(self.cache("reflection")["items"], [])
        self.assertEqual(self.cache("reflection")["until"], fresh)

    async def test_frozen_linked_contract_survives_switch_without_public_use(self):
        mid = await self.add()
        await self.run_life("invalid")
        self.assertTrue(self.cache("life_job"))
        self.cfg.reflection["use_in_chat"] = False
        self.restart()
        self.now += 901
        await self.run_life(result(changes=[change(mid)]))
        self.assertEqual(self.cache("reflection")["until"], mid)
        self.assertFalse(await self.c.services.reflection.candidates(self.cid, {"ou_alice"}))
        self.assertEqual(len(self.c.llm.calls), 1)
        self.assertTrue(self.c.llm.call_options[0]["reflection"])
        self.assertFalse(self.c.feishu.calls)

    async def test_frozen_separate_contract_survives_switch(self):
        self.cfg.reflection["daily_life"] = False
        self.restart()
        first = await self.add()
        self.assertFalse(await self.c.services.consolidation.maybe_consolidate(self.cid, NOW))
        self.cfg.reflection["daily_life"] = True
        self.restart()
        self.now += DAY
        second = await self.add("又来啦")
        await self.run_life('{"aliases":[],"cards":[],"diary":null}')
        self.assertEqual(self.rows("consolidation_state")[0]["until_id"], first)
        self.assertNotIn("reflection", self.c.llm.call_options[0])
        self.assertFalse(self.cache("reflection"))
        await self.run_life(result())
        self.assertEqual(self.cache("reflection")["until"], second)
        self.assertTrue(self.c.llm.call_options[-1]["reflection"])

    async def test_pending_input_suppresses_freeze_and_disabling_group_stops_writing(self):
        await self.add()
        with self.c.runtime.parsing("room"):
            await self.run_life()
        self.assertFalse(self.cache("life_budget"))
        self.assertFalse(self.cache("life_job"))

        async def during(*args, **kwargs):
            await self.c.conversation_repo.set_group_enabled(self.cid, False)
            return result()

        with patch.object(self.c.llm, "chat_json", side_effect=during):
            await self.life.run(self.cid)
        self.assertFalse(self.cache("reflection"))
        self.assertFalse(self.cache("public_materials"))

    async def test_concurrent_ticks_and_chat_failure_do_not_repeat_sol(self):
        bot = await self.add("寄存日出", "")
        friend = await self.add("下午两点取")
        self.c.llm.responses.extend(
            [result(materials=proposal(bot, friend).model_dump()), "invalid"]
        )
        await asyncio.gather(self.life.run(self.cid), self.life.run(self.cid))
        self.assertEqual(self.cache("public_materials")["status"], "pending")
        self.assertEqual(self.cache("reflection")["version"], 1)
        self.assertEqual(len(self.c.llm.calls), 2)
        self.now += 61
        self.restart()
        await self.run_life(DIARY)
        self.assertNotIn("reflection", self.c.llm.call_options[0])
        self.assertTrue(self.cache("daily_diary")["ready"])
        self.assertEqual(self.cache("life_budget")["calls"], 1)

    async def test_direct_reply_to_dream_is_not_a_personal_fact(self):
        await self.add("梦见了霞光铺", "", source="dream", source_message_id="om_dream")
        mid = await self.add("我就是店员", parent_id="om_dream")
        await self.run_life(result(cards=[fact("P1", mid, "我就是店员", "是店员")]))
        self.assertTrue(self.payload()["events"][-1]["parent"]["dream"])
        self.assertFalse(self.payload()["events"][-1]["fact"])
        self.assertFalse(self.rows("memories"))
        self.assertFalse(self.cache("reflection"))

    async def test_fact_only_offset_larger_than_request_keeps_unread_suffix(self):
        self.cfg.reflection["max_context_chars"] = 16000
        mid = await self.add('"' * 20000 + "还没读到的尾巴")
        with self.c.db.connect() as db:
            db.execute(
                "INSERT INTO consolidation_state(conversation_id,next_offset) VALUES(?,?)",
                (self.cid, 20000),
            )
            write(
                db,
                f"reflection:{self.cid}",
                dict(until=mid, cycle="2026-12-28", version=3, items=[]),
            )
        await self.run_life(result())
        (event,) = self.payload()["events"]
        self.assertEqual(event["offset"], 20000)
        self.assertEqual(event["text"], "还没读到的尾巴")
        self.assertTrue(event["fact"])
        self.assertFalse(event["reflect"])
        self.assertEqual(self.rows("consolidation_state")[0]["until_id"], mid)

    async def test_late_old_event_does_not_move_first_cutoff_or_count_as_today(self):
        fresh = await self.add("今天聊了一件事")
        await self.add("过期的积压", ts=self.now - DAY * 3)
        backlog = await self.add("补记前天", ts=self.now - DAY * 1.5)
        await self.run_life(result())
        self.assertEqual(
            [
                (e["mid"], e["fact"], e["reflect"], e["diary_eligible"])
                for e in self.payload()["events"]
            ],
            [(fresh, True, True, True), (backlog, True, False, False)],
        )
        self.now += DAY
        await self.run_life()
        self.assertEqual(len(self.c.llm.calls), 1)
        await self.add("下一期")
        await self.run_life()
        self.assertEqual(len(self.c.llm.calls), 1)
        self.assertEqual(self.cache("public_materials")["status"], "skipped")

    async def test_persisted_dream_reference_resists_compression_to_reality(self):
        await self.add("梦里开了店", "", source="dream", source_message_id="om_dream")
        mid = await self.add("我是店员", parent_id="om_dream")
        self.restart()
        memory = self.c.services.memory
        memory.config = replace(self.cfg, buffer_keep=0)
        self.c.llm.responses.append(
            encode(
                dict(
                    cards=[
                        dict(
                            kind="reality",
                            what="是店员",
                            source_ids=[mid],
                        )
                    ]
                )
            )
        )
        await memory.compress_conversation_memory(self.cid)
        self.assertEqual(self.rows("memories")[0]["kind"], "imagination")

    async def test_no_cross_group_or_forged_subject_even_with_matching_text(self):
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        foreign = await self.c.message_repo.append_message(
            other, "user", "我是小林", sender_open_id="ou_alice"
        )
        mid = await self.add("我是小林")
        await self.add("我也叫小林", "ou_bob")
        for speaker, message in (("P1", foreign), ("P2", mid), ("ou_alice", mid)):
            await self.run_life(result(aliases=[alias(speaker, "小林", message, "我是小林")]))
            self.assertFalse(self.rows("identity_aliases"))
            self.assertFalse(self.cache("reflection"))
            self.now += 901
        self.assertEqual(self.cache("life_budget")["calls"], 3)

    async def test_duplicate_replacement_cannot_advance_either_watermark(self):
        first = await self.add("我喝红茶")
        await self.run_life(result(cards=[fact("P1", first, "我喝红茶", "红茶", key="饮品")]))
        original = self.rows("memories")[0]
        self.now += DAY
        second = await self.add("改喝绿茶了")
        replacement = fact(
            "P1", second, "改喝绿茶了", "绿茶", key="饮品", supersedes=[original["id"]]
        )
        await self.run_life(result(cards=[replacement, replacement]))
        self.assertEqual(self.rows("memories"), [original])
        self.assertEqual(self.cache("reflection")["until"], first)
        self.assertEqual(self.rows("consolidation_state")[0]["until_id"], first)
        self.now += 901
        await self.run_life(result(cards=[replacement]))
        self.assertEqual(self.rows("memories")[0]["superseded_by"], self.rows("memories")[1]["id"])

    async def test_imported_alias_cannot_gain_confirmation_from_unrelated_new_text(self):
        old = await self.add("我叫小林", source="imported")
        fresh = await self.add("天晴了", "ou_bob")
        for status in ("confirmed", "retired"):
            claim = alias("P1", "小林", old, "我叫小林", status=status)
            claim["evidence"].append(evidence(fresh, "天晴了", "context"))
            await self.run_life(result(aliases=[claim]))
            self.now += 901
        self.assertFalse(self.rows("identity_aliases"))
        self.assertFalse(self.cache("reflection"))
        await self.run_life(
            result(aliases=[alias("P1", "小林", old, "我叫小林", status="uncertain")])
        )
        self.assertEqual(self.rows("identity_aliases")[0]["status"], "uncertain")

    async def test_supersession_valid_at_freeze_can_commit_after_old_card_expires(self):
        self.now += 3600
        self.cfg.consolidation["max_messages"] = 1
        first = await self.add("我周末登山")
        card = fact("P1", first, "我周末登山", "计划登山", key="周末")
        card.update(ttl_days=2, profile_category="current_event")
        await self.run_life(result(cards=[card]))
        old = self.rows("memories")[0]
        self.now = old["expires_at"] - 1
        second = await self.add("周末不登山了")
        await self.add("明天再聊")
        fixed = fact("P1", second, "周末不登山了", "取消登山", key="周末", supersedes=[old["id"]])
        fixed.update(profile_category="current_event")
        await self.run_life(result(cards=[fixed]))
        self.assertEqual(self.cache("life_job")["step"], 1)
        self.now += 5
        self.restart()
        await self.run_life(result())
        self.assertFalse(self.cache("life_job"))
        old, new = self.rows("memories")
        self.assertEqual(old["superseded_by"], new["id"])
        self.assertEqual(new["what"], "取消登山")

    async def test_resume_separate_large_escaped_message_after_enabling_linkage(self):
        self.cfg.reflection["daily_life"] = False
        self.cfg.consolidation["max_context_chars"] = 16000
        self.restart()
        text = '"\n' * 11000
        mid = await self.add(text)
        self.assertFalse(await self.c.services.consolidation.maybe_consolidate(self.cid, NOW))
        self.cfg.reflection["daily_life"] = True
        self.restart()
        self.now += 901
        parts = []
        for _ in range(12):
            await self.run_life('{"aliases":[],"cards":[],"diary":null}')
            row = self.payload()["events"][0]
            parts.append(row["content"])
            if row["content_complete"]:
                break
        self.assertEqual("".join(parts), text)
        self.assertEqual(self.rows("consolidation_state")[0]["until_id"], mid)

    async def test_paired_replay_keeps_evidence_and_isolates_the_new_writing_input(self):
        """Same two synthetic groups and local clock, separately routed model replies."""

        async def replay(linked):
            self.now = NOW
            self.path = str(Path(self.path).with_name(f"paired-{linked}.db"))
            self.cfg = replace(
                self.cfg,
                db_path=Path(self.path),
                reflection={**self.cfg.reflection, "daily_life": linked},
            )
            self.restart()
            self.cid = await self.c.conversation_repo.get_or_create_conversation("room")
            other = await self.c.conversation_repo.get_or_create_conversation("other")
            await self.c.message_repo.append_message(
                other, "user", "OTHER_ROOM", sender_open_id="ou_alice"
            )
            first = await self.add("我喜欢红茶。PRIVATE_PLAN", ts=NOW - 3600)
            bot = await self.add("寄存日出", "", ts=NOW - 3590)
            friend = await self.add("下午两点取", "ou_bob", ts=NOW - 3580)
            card = fact("P1" if linked else "ou_alice", first, "我喜欢红茶", "爱喝红茶", key="饮品")
            calls = []

            async def simulate(messages, **opts):
                schema = opts["response_schema"]["properties"]
                calls.append(("sol" if opts.get("reflection") else "chat", encode(messages)))
                if "materials" in schema:
                    return result(cards=[card], materials=proposal(bot, friend).model_dump())
                if "changes" in schema:
                    return encode(dict(changes=[]))
                if "diary" in schema:
                    return encode(
                        dict(
                            aliases=[],
                            cards=[card],
                            diary=dict(
                                text=json.loads(DIARY)["text"],
                                evidence=[dict(message_id=friend, quote="下午两点取")],
                            ),
                        )
                    )
                if "reply_mode" in schema:
                    return encode(dict(reply_mode="normal", reply=json.loads(DREAM)["text"]))
                return DREAM if "image_prompt" in schema else DIARY

            self.c.llm.chat_json = simulate
            auto = self.c.services.autonomous
            await auto._consolidate_and_publish(self.cid, "room")
            await asyncio.gather(*self.c.services.reflection.tasks.values())
            self.now += 15 * 3600
            await auto.tick_conversation(self.cid, "room")
            self.assertEqual(sorted(k for k, _ in calls), ["chat", "chat", "sol"])
            self.assertNotIn("OTHER_ROOM", str(calls))
            if linked:
                self.assertNotIn("PRIVATE_PLAN", str([v for k, v in calls if k == "chat"]))
            self.assertEqual([m["source"] for m in self.rows("messages")[-2:]], ["diary", "dream"])
            return self.rows("memories")

        self.assertEqual(await replay(False), await replay(True))

    def test_all_nested_structured_outputs_are_strict(self):
        schema = _normalize_strict_schema(SCHEMA)
        for obj in [schema, *schema["$defs"].values()]:
            self.assertFalse(obj["additionalProperties"])
            self.assertEqual(set(obj["required"]), set(obj["properties"]))
