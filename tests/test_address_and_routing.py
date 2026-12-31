import json
import tempfile
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path

from dafeiyu.domain.address import AddressGuard
from dafeiyu.repositories.address_repo import addresses, save_changes
from dafeiyu.repositories.visibility import invalidate, put
from dafeiyu.services.incoming import IncomingMessage
from tests.helpers import container, dialogue_decision


class AddressTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "t.db")
        self.c = container(self.path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat")
        self.r = self.c.services.reply

    async def add(self, mid, text, ts=10, who="alice", mentions=()):
        item = IncomingMessage(mid, "chat", who, "小林", text, True, sent_at=ts)
        local = await self.c.message_repo.append_message(
            self.cid,
            "user",
            text,
            sender_open_id=who,
            sender_name="小林",
            source_message_id=mid,
            mentions=mentions,
            ts=ts,
        )
        return item, local

    async def change(self, mid, text, *ops, ts=10):
        item, local = await self.add(mid, text, ts)
        changes = [dict(index=1, op=op, name=n, quote=text) for op, n in ops]
        self.c.llm.decision_responses.append(
            dialogue_decision(["alice"], changes=changes, need_memory=False)
        )
        await self.r.generate(self.cid, [item], {local})
        return local

    async def test_change_replay_order_reopen_revoke_and_group(self):
        await self.change("ban", "别直呼姓名", ("ban_display", ""))
        await self.change("rename", "以后叫我梨子", ("prefer", "梨子"), ts=30)
        await self.change("rename", "以后叫我梨子", ("prefer", "梨子"), ts=30)
        await self.change("older", "叫我松子", ("prefer", "松子"), ts=20)
        last = await self.change("stop", "别叫我梨子", ("ban", "梨子"), ts=40)
        reopened = container(self.path)
        self.addAsyncCleanup(reopened.runtime.close)
        self.assertEqual((await addresses(reopened.db, self.cid))["alice"].choice("小林"), "")
        self.assertEqual(await addresses(reopened.db, self.cid + 1), {})
        with self.c.db.connect() as conn:
            self.assertEqual(
                conn.execute(
                    "SELECT count(*) FROM sys_cache WHERE key GLOB 'address:*'"
                ).fetchone()[0],
                4,
            )
            invalidate(conn, self.cid, last)
        self.assertEqual((await addresses(reopened.db, self.cid))["alice"].choice("小林"), "梨子")

    async def test_merged_speakers_validate_atomic_and_scoped_release(self):
        a, _ = await self.add("x", "别叫我小林，叫我阿梨")
        b, _ = await self.add("y", "以后叫我团子", who="bob")
        changes = [
            dict(index=i, op=op, name=n, quote=t)
            for i, op, n, t in [
                (1, "ban", "小林", a.text),
                (1, "prefer", "阿梨", a.text),
                (2, "prefer", "团子", b.text),
            ]
        ]
        with self.assertRaises(ValueError):
            await save_changes(
                self.c.db, self.cid, [a, replace(b, sender_open_id="alice")], changes, 0
            )
        self.assertEqual(await addresses(self.c.db, self.cid), {})
        await save_changes(self.c.db, self.cid, [a, b], changes, 0)
        await self.change("z", "可以叫我小林了", ("allow", "小林"))
        states = await addresses(self.c.db, self.cid)
        self.assertEqual(states["alice"].choice("小林"), "阿梨")
        self.assertFalse(states["alice"].banned)
        self.assertEqual(states["bob"].choice("小林"), "团子")

    async def test_direct_greeting_keeps_rule_and_blocks_leak(self):
        await self.change("a", "别喊我的姓名", ("ban_display", ""))
        item, mid = await self.add("g", "早安！")
        self.c.llm.responses.append(json.dumps({"reply": "早啊，小林！", "reply_mode": "reaction"}))
        reply = await self.r.generate(self.cid, [item], {mid})
        self.assertNotIn("小林", reply.text)
        self.assertNotIn("小林", str(self.c.llm.chat_calls[-1]))
        self.assertEqual(len(self.c.llm.calls), 3)
        self.assertFalse(self.c.llm.call_options[-1]["web_search"])
        for kwargs in [
            dict(parent_id="a"),
            dict(thread_id="x"),
            dict(mentions=({"open_id": "x"},)),
            dict(text="早安，别叫我阿梨"),
            dict(text="收到"),
            dict(voice_requested=True),
        ]:
            self.assertFalse(self.r._plain_greeting(self.cid, [replace(item, **kwargs)]))
        self.assertFalse(self.r._plain_greeting(self.cid, [item, item]))
        self.c.runtime.chat_pending_messages[self.cid] = [item]
        self.assertFalse(self.r._plain_greeting(self.cid, [item]))

    async def test_short_evidence_only_valid_source(self):
        item, mid = await self.add("source", "我喜欢海蓝。")
        card = dict(
            id=1,
            subject_ids=["alice"],
            evidence=[dict(message_id=mid, reporter_id="alice", quote=item.text, relation="self")],
        )

        read = partial(self.c.memory_repo.short_evidence, subjects={"alice"})
        self.assertEqual(await read(self.cid, [card], 0), {1: ("alice", item.text)})
        self.assertEqual(await read(self.cid + 1, [card], 0), {})
        for patch in [
            dict(legacy_unverified=True),
            dict(reporter_id="bob"),
            dict(quote="别的原文"),
            dict(relation="compression_context"),
        ]:
            self.assertEqual(
                await read(
                    self.cid, [dict(card, evidence=[dict(card["evidence"][0], **patch)])], 0
                ),
                {},
            )
        with self.c.db.connect() as conn:
            put(conn, f"hidden:{mid}", 1)
        self.assertEqual(await read(self.cid, [card], 0), {})

    async def test_pending_topic_and_explicit_release_are_not_greetings(self):
        await self.c.conversation_repo.mutate_state(
            self.cid,
            lambda s: {
                **s,
                "last_proactive_answered": False,
                "last_proactive_topic": "喝茶",
                "last_proactive_ts": 1,
            },
        )
        item, mid = await self.add("hi", "你好")
        await self.r.generate(self.cid, [item], {mid})
        self.assertTrue(self.c.llm.call_options[0]["decision"])
        await self.change("hide", "不要直呼姓名", ("ban_display", ""))
        await self.change("single", "可以重新叫我阿梨了", ("allow", "阿梨"), ("allow_display", ""))
        self.assertTrue((await addresses(self.c.db, self.cid))["alice"].hide_display)
        self.assertIn("未通过", str(self.c.llm.chat_calls[-1]))

    async def test_evidence_retrieval_through_decision_and_chat(self):
        source, mid = await self.add(
            "claim", "我猜她养了猫。", who="bob", mentions=({"open_id": "alice", "name": "小林"},)
        )
        ref = {"message_id": mid, "reporter_id": "bob", "relation": "mention", "quote": source.text}
        with self.c.db.connect() as db:
            card = db.execute(
                """INSERT INTO memories(conversation_id,kind,what,who,created_at,subject_ids,reporter_ids,evidence,origin)
            VALUES(?,'hearsay','可能养猫','群友',1,'["alice"]','["bob"]',?,'daily')""",
                (self.cid, json.dumps([ref])),
            ).lastrowid
            db.execute("UPDATE conversations SET summary_until_id=? WHERE id=?", (mid, self.cid))
        await self.c.memory_repo.store_embedding(card, "可能养猫", [1, 0, 0])
        await self.c.system_repo.set_sys_cache(
            "chat_member_names:chat", json.dumps({"bob": "小舟"})
        )
        item, local = await self.add("question", "谁说我养猫？")
        for evidence, ambiguous in [(False, False), (True, False), (True, True)]:
            self.c.llm.decision_responses.append(
                dialogue_decision(["alice"], need_evidence=evidence, ambiguous=ambiguous)
            )
            await self.r.generate(self.cid, [item], {local})
            prompt = str(self.c.llm.chat_calls[-1])
            self.assertEqual(source.text in prompt, evidence and not ambiguous)
            if evidence and not ambiguous:
                self.assertIn("小舟", prompt)
                self.assertIn('"发言人":"P2"', prompt)
                self.assertNotIn("bob", prompt)

    async def test_other_member_can_still_use_same_name(self):
        await self.change("a", "别叫我小林了，改叫阿梨", ("ban", "小林"), ("prefer", "阿梨"))
        item, mid = await self.add("b", "我和她怎么叫", who="bob")
        self.c.llm.responses.append(json.dumps({"reply": "小林、阿梨。", "reply_mode": "normal"}))
        result = await self.r.generate(
            self.cid, [replace(item, mentions=({"open_id": "alice", "name": "小林"},))], {mid}
        )
        self.assertEqual(result.text, "小林、阿梨。")
        self.assertIn("【提及 P2】", self.c.llm.chat_calls[-1][-1]["content"])

    async def test_third_party_and_quoted_proposals_cannot_rename_reporter(self):
        for i, (text, quote) in enumerate(
            [
                ("你以后叫她丸子吧，她肯定喜欢。", "你以后叫她丸子吧"),
                ("他说“以后叫我丸子”。", "以后叫我丸子"),
                ("请叫@小林 丸子。", "请叫@小林 丸子"),
            ]
        ):
            item, _ = await self.add(str(i), text)
            change = dict(index=1, op="prefer", name="丸子", quote=quote)
            with self.assertRaises(ValueError):
                await save_changes(self.c.db, self.cid, [item], [change], 0)
        self.assertFalse(await addresses(self.c.db, self.cid))
        item, _ = await self.add("mine", "@小舟 以后叫我“丸子”。")
        await save_changes(
            self.c.db,
            self.cid,
            [replace(item, mentions=({"open_id": "bob"},))],
            [dict(change, quote=item.text)],
            0,
        )
        self.assertEqual((await addresses(self.c.db, self.cid))["alice"].preferred, "丸子")

    async def test_name_check_respects_longer_approved_name_and_ordinary_word(self):
        guard = AddressGuard({"小林", "饭"}, {"小林子"})
        self.assertFalse(guard.blocks("小林子，记得吃饭。"))
        self.assertTrue(guard.blocks("小林，还是小林子？"))
        self.assertTrue(guard.blocks("饭，早安。"))

    async def test_negative_and_quoted_requests_cannot_reverse_an_address_ban(self):
        for index, (text, quote, op, name) in enumerate(
            [
                ("别叫我小林", "叫我小林", "allow", "小林"),
                ("不要直呼我的姓名", "不要直呼我的姓名", "allow_display", ""),
                ("别叫我小林", "小林", "prefer", "小林"),
                ("别叫我小林，可以叫我阿青", "小林", "allow", "小林"),
                ("他说“叫我小林”", "小林", "prefer", "小林"),
                ("以后叫她小林吧", "小林", "prefer", "小林"),
                ("不能叫我小林", "能叫我小林", "allow", "小林"),
            ]
        ):
            item, _ = await self.add(f"bad{index}", text)
            with self.subTest(text=text, op=op), self.assertRaises(ValueError):
                await save_changes(
                    self.c.db, self.cid, [item], [dict(index=1, op=op, name=name, quote=quote)], 0
                )
        self.assertFalse(await addresses(self.c.db, self.cid))

    async def test_multisubject_evidence_is_scoped_to_requested_person(self):
        refs = []
        for actor, text in [("alice", "我想去西湖"), ("bob", "我想去北海")]:
            _, mid = await self.add(actor, text, who=actor)
            refs.append(dict(message_id=mid, reporter_id=actor, relation="self", quote=text))
        with self.c.db.connect() as db:
            card = db.execute(
                """INSERT INTO memories(conversation_id,kind,what,who,created_at,subject_ids,reporter_ids,evidence,origin)
            VALUES(?,'reality','大家聊出游','群友',1,'["alice","bob"]','["alice","bob"]',?,'daily')""",
                (self.cid, json.dumps(refs)),
            ).lastrowid
        await self.c.memory_repo.store_embedding(card, "出游", [1, 0, 0])
        for actor, yes, no in [("alice", "西湖", "北海"), ("bob", "北海", "西湖")]:
            block = await self.c.services.memory.build_recall_block(
                self.cid, query="出游", subject_ids={actor}, with_evidence=True
            )
            self.assertNotIn(no, block)
            self.assertIn(yes, block)

    async def test_shorter_preferred_form_and_explicit_reversal(self):
        await self.change("short", "别叫我小林子，叫我小林", ("ban", "小林子"), ("prefer", "小林"))
        state = (await addresses(self.c.db, self.cid))["alice"]
        self.assertEqual(state.choice("阿青"), "小林")
        self.assertEqual(state.banned, {"小林子"})
        await self.change(
            "allow", "之前说别叫我小林子，现在可以重新叫我小林子", ("allow", "小林子")
        )
        self.assertFalse((await addresses(self.c.db, self.cid))["alice"].banned)

    async def test_reporter_mention_must_reference_the_requested_subject(self):
        item, mid = await self.add(
            "claim", "听说她搬家了", who="bob", mentions=({"open_id": "carol"},)
        )
        ref = dict(message_id=mid, reporter_id="bob", relation="mention", quote=item.text)
        card = dict(id=1, subject_ids=["alice", "carol"], evidence=[ref])
        read = self.c.memory_repo.short_evidence
        self.assertEqual(await read(self.cid, [card], 0, {"alice"}), {})
        self.assertEqual(await read(self.cid, [card], 0, {"carol"}), {1: ("bob", item.text)})
        with self.c.db.connect() as db:
            put(db, f"member:{self.cid}:bob", {"no_public": True})
        self.assertEqual(await read(self.cid, [card], 0, {"carol"}), {})
