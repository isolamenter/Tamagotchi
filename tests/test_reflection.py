import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dafeiyu.domain.reflection import Changes, apply_changes, encode
from dafeiyu.integrations.feishu_client import DeliveryRejected
from dafeiyu.integrations.llm_client import LLMClient
from tests.helpers import container, dialogue_decision, event, participation_eval
from tests.test_llm_client import make_response

NOW = datetime(2026, 12, 29, 11, tzinfo=UTC).timestamp()
DAY = 86400
EMPTY = encode({"changes": []})


def change(mid, quote="猜谜先提示", **extra):
    return {
        **dict(
            op="add",
            target="",
            kind="preference",
            subject="P1",
            summary="猜谜偏好",
            cue="再次猜谜",
            effect="先给线索",
            stop="明确要求答案",
            earliest="",
            expires="",
            evidence=[dict(message=f"M{mid}", quote=quote)],
        ),
        **extra,
    }


def select(raw, key):
    return encode(dict(json.loads(raw), reflection=dict(reviewed=True, use=[key], dismiss=[])))


class ReflectionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "test.db")
        self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat-fixture")
        self.s = self.c.services.reflection
        self.s.config = replace(self.c.config, long_term_model="gpt-6.2-sol")
        self.llm = self.c.llm

    async def add(self, text="猜谜先提示", ts=NOW - 1, sender="alice", **kw):
        return await self.c.message_repo.append_message(
            self.cid, "user", text, sender_open_id=sender, ts=ts, **kw
        )

    async def seed(self, kind="preference"):
        mid = await self.add()
        self.llm.responses.append(encode(dict(changes=[change(mid, kind=kind)])))
        self.assertTrue(await self.s.run(self.cid, NOW))
        return self.s.repo.current(self.cid)["items"][0]["id"]

    def pending_text(self, reviewed=False):
        with self.c.db.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO sys_cache(key,val) VALUES('inbox:test',?)",
                (
                    encode(
                        dict(
                            message=dict(chat_id="chat-fixture", message_type="text"),
                            reviewed=reviewed,
                        )
                    ),
                ),
            )

    async def test_reflection_waits_before_model_and_checkpoint_without_rebilling(self):
        await self.add()
        prepare = self.s._prepare

        def prepare_with_input(*args):
            self.pending_text()
            return prepare(*args)

        async def respond(*args, **kwargs):
            self.pending_text()
            return EMPTY

        with (
            patch.object(self.s, "_prepare", side_effect=prepare_with_input),
            patch.object(self.llm, "chat_json", side_effect=respond) as model,
            patch("asyncio.sleep", side_effect=lambda delay: self.pending_text(True)) as wait,
            self.assertLogs("dafeiyu", level="INFO") as logs,
        ):
            self.assertTrue(await self.s.run(self.cid, NOW))
        self.assertEqual(wait.await_count, 2)
        model.assert_awaited_once()
        budget = json.loads(await self.c.system_repo.get_sys_cache(f"life_budget:{self.cid}"))
        self.assertEqual(budget["calls"], 1)
        self.assertTrue(all(r.levelname == "INFO" for r in logs.records))
        self.assertIn("stage=before_model", str(logs.output))
        self.assertIn("stage=checkpoint", str(logs.output))

    async def test_pending_review_is_bounded_and_does_not_bypass_withdrawal(self):
        await self.add()
        self.pending_text()
        with patch("asyncio.sleep") as wait, self.assertLogs("dafeiyu", level="INFO") as logs:
            self.assertFalse(await self.s.run(self.cid, NOW))
        self.assertEqual(wait.await_count, 3)
        self.assertIn("reflection deferred", str(logs.output))
        self.assertFalse(self.llm.calls)
        self.assertEqual(self.s.repo.current(self.cid), {})
        with self.assertRaisesRegex(DeliveryRejected, "visibility changed"):
            await self.c.message_repo.check_inputs(self.cid, 1, public=True)

    async def test_pending_review_cancels_interjection_before_or_after_decision(self):
        auto = self.c.services.autonomous
        await self.add(source="observer", is_observer=True)
        self.pending_text()
        with (
            patch("time.time", return_value=NOW),
            patch.object(auto.scheduled, "maybe_publish", return_value=(False, False)),
            self.assertLogs("dafeiyu", level="INFO") as logs,
        ):
            self.assertFalse(await auto.maybe_interject(self.cid, "chat-fixture"))
            self.assertFalse(self.llm.calls)
            with patch.object(auto, "evaluate_proactive_speaking") as evaluate:
                evaluate.return_value.choice.action = "reply"
                self.assertFalse(await auto.maybe_interject(self.cid, "chat-fixture"))
                evaluate.assert_awaited_once()
        self.assertEqual(str(logs.output).count("reason=unreviewed_inputs"), 2)
        self.assertTrue(all(r.levelname == "INFO" for r in logs.records))
        self.assertFalse(self.c.feishu.calls)

    async def test_sol_routing(self):
        client = LLMClient.__new__(LLMClient)
        client.config = replace(self.s.config, reply_reasoning_effort="low")
        client.provider = "openai"
        create = AsyncMock(return_value=make_response(EMPTY))
        client.client = SimpleNamespace(responses=SimpleNamespace(create=create))
        await client.chat_json(
            [{"role": "user", "content": "x"}],
            reflection=True,
            temperature=0.2,
            max_tokens=6000,
            response_schema=Changes.model_json_schema(),
        )
        opts = create.await_args.kwargs
        self.assertEqual(opts["model"], "gpt-6.2-sol")
        self.assertNotIn("tools", opts)
        self.assertNotIn("temperature", opts)
        self.assertNotIn("reasoning", opts)
        self.assertTrue(opts["text"]["format"]["strict"])

    async def test_cycle_and_scope(self):
        await self.add("旧消息", NOW - 2 * DAY)
        for src in ("manual", "dream", "diary", "proactive"):
            await self.c.message_repo.append_message(
                self.cid, "assistant", src, source=src, ts=NOW - 2
            )
        await self.add("补录", source="imported")
        await self.add("图片说明", content_kind="image")
        self.assertFalse(await self.s.run(self.cid, NOW - 1))
        await self.add(source="observer")
        self.llm.responses.append(EMPTY)
        self.assertEqual(
            await asyncio.gather(self.s.run(self.cid, NOW), self.s.run(self.cid, NOW)),
            [True, False],
        )
        await self.add("晚到")
        self.assertFalse(await self.s.run(self.cid, NOW + 60))
        self.assertEqual(len(self.llm.calls), 1)
        payload = json.loads(self.llm.calls[0][1]["content"])
        self.assertEqual([r["text"] for r in payload["events"]], ["proactive", "猜谜先提示"])
        self.assertNotIn("alice", encode(payload))
        self.assertTrue(self.llm.call_options[0]["reflection"])
        self.assertFalse(self.c.feishu.calls)
        self.llm.responses.append(EMPTY)
        self.assertTrue(await self.s.run(self.cid, NOW + DAY))
        self.assertFalse(await self.s.run(self.cid, NOW + 2 * DAY))
        self.assertEqual(len(self.llm.calls), 2)
        with self.c.db.connect() as db:
            for t in ("memories", "identity_aliases", "consolidation_state"):
                self.assertEqual(db.execute("SELECT COUNT(*) FROM " + t).fetchone()[0], 0)
            self.assertEqual(
                db.execute("SELECT summary_until_id FROM conversations").fetchone()[0], 0
            )

    async def test_snapshot_and_retraction(self):
        mid = await self.add()

        async def during(*args, **kwargs):
            await self.add("以后直接给答案", NOW + 5)
            return encode(dict(changes=[change(mid)]))

        with patch.object(self.llm, "chat_json", side_effect=during):
            self.assertTrue(await self.s.run(self.cid, NOW))
        hints = await self.s.candidates(self.cid, {"alice"})
        key = next(iter(hints.items))
        self.assertEqual(hints.payload()["updates"], {str(mid + 1): "以后直接给答案"})
        hints.select(
            {"reviewed": True, "use": [key], "dismiss": [{"id": key, "message": str(mid + 1)}]}
        )
        self.assertEqual(await self.s.resolve(self.cid, hints, {"alice"}), ("", ()))
        self.assertIsNone(await self.s.candidates(self.cid, {"alice"}))
        self.llm.responses.append(EMPTY)
        self.assertTrue(await self.s.run(self.cid, NOW + DAY))
        self.assertFalse(self.s.repo.current(self.cid)["items"])

    async def test_invalid_or_cross_group_evidence_retries_same_snapshot(self):
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        foreign = await self.c.message_repo.append_message(
            other, "user", "猜谜先提示", sender_open_id="alice", ts=NOW
        )
        mid = await self.add()
        self.llm.responses.extend(
            [
                encode(dict(changes=[change(mid), change(foreign)])),
                encode(dict(changes=[change(mid)])),
            ]
        )
        self.assertFalse(await self.s.run(self.cid, NOW))
        self.assertEqual(self.s.repo.current(self.cid), {})
        self.assertFalse(await self.s.run(self.cid, NOW + 899))
        self.assertTrue(await self.s.run(self.cid, NOW + 900))
        self.assertEqual(self.llm.calls[0], self.llm.calls[1])
        self.assertIsNone(await self.s.candidates(other, {"alice"}))
        self.assertIsNone(await self.s.candidates(self.cid, {"bob"}))
        self.assertIsNone(await self.s.candidates(self.cid, {"alice", "bob"}))

    async def test_chunk_recovery_and_budget(self):
        self.s.config.reflection.update(max_context_chars=16000, max_calls_per_day=1)
        raw = "猜谜先提示" + '甲"乙' * 6000
        mid = await self.add(raw)
        self.llm.responses.append(encode(dict(changes=[change(mid)])))
        self.assertFalse(await self.s.run(self.cid, NOW))
        self.assertFalse(await self.s.run(self.cid, NOW + 2000))
        self.assertEqual(len(self.llm.calls), 1)
        self.assertEqual(self.s.repo.current(self.cid), {})
        second = container(self.path)
        self.addAsyncCleanup(second.runtime.close)
        s = second.services.reflection
        s.config = self.s.config
        second.llm.responses.extend([EMPTY] * 10)
        for n in range(1, 10):
            if await s.run(self.cid, NOW + n * DAY):
                break
        calls = self.llm.calls + second.llm.calls
        chunks = [json.loads(c[-1]["content"])["events"][0] for c in calls]
        self.assertEqual("".join(e["text"] for e in chunks), raw)
        self.assertTrue(all(sum(len(m["content"]) for m in c) <= 16000 for c in calls))
        self.assertEqual(s.repo.current(self.cid)["version"], 1)
        self.assertEqual(len(s.repo.current(self.cid)["items"]), 1)

    async def test_direct_fast_loop_uses_existing_decision_and_records_once(self):
        with patch("time.time", return_value=NOW + 60):
            key = await self.seed("intention")
            self.llm.decision_responses.append(select(dialogue_decision(["alice"]), key))
            self.llm.responses.append(
                encode(
                    dict(reply_mode="normal", reply="先看第二行", used_intentions=[key, "invented"])
                )
            )
            await self.c.services.reply.handle_message_event(event("这道谜呢？"))
            self.assertIn("先给线索", encode(self.llm.chat_calls[-1]))
            self.assertEqual(len(self.llm.chat_calls), 2)
            self.assertIn("reply", [r[0] for r in self.c.feishu.calls])
            self.assertIsNone(await self.s.candidates(self.cid, {"alice"}))
            marks = json.loads(
                await self.c.system_repo.get_sys_cache(f"reflection_marks:{self.cid}")
            )
            self.assertIn("sent", marks[key])

    async def test_proactive_uses_existing_gate(self):
        key = await self.seed()
        mid = await self.add("这道谜呢？", NOW + 1, source="observer", is_observer=True)
        auto = self.c.services.autonomous
        state = await self.c.conversation_repo.load_conversation_state(self.cid)
        rows = await self.c.message_repo.recent_messages(self.cid, limit=15)
        for score in (0, 1):
            self.llm.responses.append(
                select(participation_eval(bot_relevance=score, reason="接话", topic="猜谜"), key)
            )
            choice = await auto._decide_participation(self.cid, rows, state, NOW + 2, {mid})
            self.assertEqual(choice.action, "reply" if score else "silent")
        await auto._prepare_interjection(self.cid, choice.reason, choice=choice)
        self.assertIn("先给线索", encode(self.llm.chat_calls[-1]))
        self.assertFalse(self.c.feishu.calls)

    async def test_delivery_rejection_is_not_completion(self):
        with patch("time.time", return_value=NOW + 60):
            key = await self.seed("intention")
            self.c.feishu.fail = "text"
            with self.assertRaises(DeliveryRejected):
                await self.c.services.delivery.send(
                    self.cid, "chat-fixture", "test", used_intentions=(key,)
                )
            self.assertIsNotNone(await self.s.candidates(self.cid, {"alice"}))
            self.c.feishu.fail = "reply"
            with self.assertRaises(RuntimeError):
                await self.c.services.delivery.send(
                    self.cid, "chat-fixture", "test", reply_to="x", used_intentions=(key,)
                )
            self.assertIsNone(await self.s.candidates(self.cid, {"alice"}))

    async def test_personal_intention_checks_before_reserving(self):
        key = await self.seed("intention")

        async def send():
            await self.c.services.delivery.send(
                self.cid, "chat-fixture", "先看第二行", used_intentions=(key,), reflection_version=1
            )

        with patch("time.time", return_value=NOW + 7 * DAY), self.assertRaises(ValueError):
            await send()
        with patch("time.time", return_value=NOW + 1):
            with (
                patch.dict(self.s.config.reflection, use_in_chat=False),
                self.assertRaises(ValueError),
            ):
                await send()
            await self.c.conversation_repo.set_group_enabled(self.cid, False)
            with self.assertRaises(ValueError):
                await send()
            await self.c.conversation_repo.set_group_enabled(self.cid, True)
            with (
                patch("dafeiyu.repositories.reflection_repo.write", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                await send()
            mid = await self.add("以后不要提示了", NOW + 1)
            with self.assertRaisesRegex(ValueError, "unchecked"):
                await send()
            hints = await self.s.candidates(self.cid, {"alice"})
            hints.select(dict(reviewed=True, use=[], dismiss=[dict(id=key, message=str(mid))]))
            await self.s.resolve(self.cid, hints, {"alice"})
            with self.assertRaisesRegex(ValueError, "unavailable"):
                await send()
        self.assertFalse(self.c.feishu.calls)
        self.assertIsNone(await self.s.candidates(self.cid, {"alice"}))

    async def test_new_reflection_version_blocks_prepared_chat_even_with_same_id(self):
        key = await self.seed("intention")
        self.llm.decision_responses.append(select(dialogue_decision(["alice"]), key))
        self.llm.responses.append(
            encode(dict(reply_mode="normal", reply="看第二行", used_intentions=[key]))
        )
        with patch("time.time", return_value=NOW + 1):
            item = await self.c.services.incoming.parse(event("这道谜呢？"))
            reply = await self.c.services.reply.generate(self.cid, [item], set())
        self.assertEqual(reply.reflection_version, 1)
        self.assertEqual(reply.used_intentions, (key,))
        await self.add("新进展", NOW + DAY - 1)
        self.llm.responses.append(EMPTY)
        self.assertTrue(await self.s.run(self.cid, NOW + DAY))
        self.assertEqual(self.s.repo.current(self.cid)["items"][0]["id"], key)
        with patch("time.time", return_value=NOW + DAY + 1):
            for ids in (reply.used_intentions, ()):
                with self.assertRaises((DeliveryRejected, ValueError)):
                    await self.c.services.delivery.send(
                        self.cid,
                        "chat-fixture",
                        reply.text,
                        used_intentions=ids,
                        reflection_version=reply.reflection_version,
                    )
        self.assertEqual(self.c.feishu.calls, [("identity",)])

    async def test_cross_day_and_expiration(self):
        first = await self.add()
        self.llm.responses.append(EMPTY)
        self.assertTrue(await self.s.run(self.cid, NOW))
        second = await self.add(ts=NOW + DAY - 1)
        proposal = change(second, kind="impression")
        proposal["evidence"].append(change(first)["evidence"][0])
        self.llm.responses.append(encode(dict(changes=[proposal])))
        self.assertTrue(await self.s.run(self.cid, NOW + DAY))
        self.assertTrue(self.s.repo.context(self.cid, {"alice"}, NOW + DAY)[0])
        self.assertFalse(self.s.repo.context(self.cid, {"alice"}, NOW + 15 * DAY)[0])

    def test_invalid_claims(self):
        src = dict(id="M1", mid=1, text="猜谜先提示", ts=NOW, speaker="P1")
        for entry, speaker in [
            (change(1), "assistant"),
            (change(1, subject="P2"), "P1"),
            (change(1, kind="impression"), "P1"),
            (change(1, quote="编的"), "P1"),
            (change(1, op="end", target="foreign"), "P1"),
        ]:
            with self.assertRaises(ValueError):
                apply_changes(
                    encode(dict(changes=[entry])),
                    [],
                    [dict(src, speaker=speaker)],
                    {"P1": "alice", "P2": "bob"},
                    NOW,
                    8,
                )

    async def test_blocked_sol_does_not_block_chat_or_restore_withdrawn_intention(self):
        key = await self.seed()
        mid = await self.add("不要提示", NOW + DAY - 1)
        started, finish = asyncio.Event(), asyncio.Event()

        async def waiting(*args, **kwargs):
            started.set()
            await finish.wait()
            return EMPTY

        with patch.object(self.llm, "chat_json", side_effect=waiting):
            task = asyncio.create_task(self.s.run(self.cid, NOW + DAY))
            await asyncio.wait_for(started.wait(), 1)
            try:
                self.assertFalse(self.c.runtime.chat_lock(self.cid).locked())
                self.assertEqual(self.s.repo.current(self.cid)["version"], 1)
                await self.s.record(self.cid, [key], {"withdrawn": str(mid)})
            finally:
                finish.set()
            self.assertTrue(await task)
        self.assertEqual(self.s.repo.current(self.cid)["items"], [])

    async def test_disabled_and_observer_flush_failure(self):
        await self.add()
        with patch.object(self.s.observer, "flush_observer_buffer", new=AsyncMock()):
            self.c.runtime.observer_buffer[self.cid] = [{}]
            self.assertFalse(await self.s.run(self.cid, NOW))
            self.c.runtime.observer_buffer.clear()
        self.s.config = replace(self.s.config, long_term_model="")
        self.assertFalse(await self.s.run(self.cid, NOW))
        self.assertFalse(self.llm.calls)
        self.assertEqual(self.s.repo.current(self.cid), {})

    async def test_30_day_two_group_replay(self):
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        key = None
        for day in range(30):
            now = NOW + day * DAY
            text = "以后直接说答案" if day == 12 else "猜谜先提示" if day == 0 else "这道谜呢"
            mid = await self.add(text, now - 1)
            await self.c.message_repo.append_message(
                other, "user", "好呀", sender_open_id="alice", ts=now - 1
            )
            changes = []
            if day == 0:
                changes.append(change(mid))
            elif day == 12:
                changes.append(change(mid, text, op="revise", target=key, effect="直接揭晓"))
            self.llm.responses.extend([encode(dict(changes=changes)), EMPTY])
            self.assertTrue(await self.s.run(self.cid, now))
            self.assertTrue(await self.s.run(other, now))
            with patch("time.time", return_value=now + 1):
                key = self.s.repo.current(self.cid)["items"][0]["id"]
                self.assertIsNone(await self.s.candidates(other, {"alice"}))
                self.s.config.reflection["use_in_chat"] = False
                self.assertIsNone(await self.s.candidates(self.cid, {"alice"}))
                self.s.config.reflection["use_in_chat"] = True
                hints = await self.s.candidates(self.cid, {"alice"})
                hints.select({"reviewed": True, "use": [key], "dismiss": []})
                self.assertIn("先给线索" if day < 12 else "直接揭晓", hints.guidance({"alice"})[0])
        self.assertEqual(self.s.repo.current(self.cid)["version"], 30)
        self.assertEqual(len(self.llm.calls), 60)
        self.assertFalse(self.c.feishu.calls)
