import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from dafeiyu.services.incoming import IncomingMessage
from tests.helpers import container, dialogue_decision, participation_eval


class ConversationQualityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = container(str(Path(tmp.name) / "p2.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation("chat-fixture")
        self.now = time.time()
        self.item = IncomingMessage(
            "new", "chat-fixture", "alice", "小舟", "真的吗？", True, sent_at=self.now
        )

    async def test_followup_grounding_only_when_a_prior_answer_is_visible(self):
        rule = self.c.config.prompts["dialogue_decision"]["followup"]

        async def ask(item):
            await self.c.services.reply.generate(self.cid, [item], set())
            return rule in str(self.c.llm.chat_calls[-1])

        self.assertFalse(await ask(self.item))
        await self.c.message_repo.append_message(self.cid, "assistant", "我会选第一款。")
        self.assertTrue(await ask(self.item))
        self.assertFalse(await ask(replace(self.item, text="早安")))
        self.assertFalse(await ask(replace(self.item, thread_id="unrelated")))

    async def test_direct_reference_cannot_credit_another_message(self):
        await self.c.services.delivery.send(
            self.cid, "chat-fixture", "要去书店吗？", source="proactive"
        )
        target = self.c.runtime.last_interjection_mid[self.cid]
        await self.c.conversation_repo.mutate_state(
            self.cid,
            lambda s: {
                **s,
                "last_proactive_ts": self.now - 1,
                "last_proactive_topic": "书店",
                "last_proactive_answered": False,
            },
        )
        for parent, expected in [("other", False), (target, True), ("", True)]:
            self.c.llm.decision_responses.append(dialogue_decision(["alice"], answered=True))
            ans = await self.c.services.reply.generate(
                self.cid, [replace(self.item, parent_id=parent)], set()
            )
            self.assertEqual(ans.proactive_answered, expected)
            data = json.loads(self.c.llm.calls[-2][-1]["content"])
            self.assertEqual(data["current"][0]["after_proactive"], expected)
        await self.c.services.delivery.send(self.cid, "chat-fixture", "日记", source="diary")
        self.assertNotIn(self.cid, self.c.runtime.last_interjection_mid)

    async def test_observer_wrong_reference_or_old_input_does_not_credit_topic(self):
        self.c.runtime.last_interjection_mid[self.cid] = "bot"
        state = {
            "last_proactive_ts": self.now - 10,
            "last_reply_ts": self.now - 10,
            "last_proactive_topic": "电影",
            "last_proactive_answered": False,
        }
        for parent, age, expected in [
            ("another", 1, False),
            ("bot", 20, False),
            ("bot", 1, True),
            ("", 1, True),
        ]:
            row = dict(
                id=7,
                role="user",
                content="这部？",
                sender_open_id="alice",
                sender_name="小舟",
                source_message_id="new",
                is_observer=True,
                parent_id=parent,
                ts=self.now - age,
            )
            self.c.llm.responses.append(participation_eval(action="silent", answered=True))
            result = await self.c.services.autonomous._decide_participation(
                self.cid, [row], state, self.now, {7}
            )
            self.assertEqual(result.answered, expected)
            self.assertEqual(result.action, "silent")

    async def test_four_matching_cards_can_carry_exact_evidence_without_extra_model_calls(self):
        for i in range(5):
            quote = f"证据片段{i}"
            mid = await self.c.message_repo.append_message(
                self.cid, "user", quote, sender_open_id="alice", source_message_id=f"s{i}"
            )
            ref = dict(quote=quote, message_id=mid, relation="self", reporter_id="alice")
            with self.c.db.connect() as db:
                card = db.execute(
                    """INSERT INTO memories(conversation_id,kind,what,who,created_at,subject_ids,reporter_ids,evidence,origin)
                VALUES(?,'reality','型号','群友',1,'["alice"]','["alice"]',?,'daily')""",
                    (self.cid, json.dumps([ref])),
                ).lastrowid
            await self.c.memory_repo.store_embedding(card, "型号", [1, 0, 0])
        block = await self.c.services.memory.build_recall_block(
            self.cid, query="型号", subject_ids={"alice"}, with_evidence=True
        )
        self.assertEqual(block.count("证据片段"), 4)
        self.assertNotIn("证据片段0", block)
        self.assertLessEqual(len(block), 8000)
        self.assertFalse(self.c.llm.calls)
