"""The two Sol requests must enforce the same scope rules as the ledger."""

import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from pydantic import ValidationError

from dafeiyu.domain import daily_life, reflection
from dafeiyu.integrations.llm_client import LLMClient
from dafeiyu.services.daily_diagnostics import DailyAttempt
from tests.helpers import make_config
from tests.test_daily_life import result
from tests.test_llm_client import make_response
from tests.test_reflection import EMPTY, NOW, change

SCOPE = ("cue", "effect", "stop")


class ReflectionScopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_responses_requests_constrain_each_active_field_in_both_modes(self):
        client = LLMClient.__new__(LLMClient)
        client.config = make_config(LONG_TERM_MODEL="fixture-sol")
        client.provider = "openai"
        for schema, prompt, response in (
            (reflection.Changes.model_json_schema(), reflection.PROMPT, EMPTY),
            (daily_life.SCHEMA, daily_life.PROMPT, result()),
        ):
            create = AsyncMock(return_value=make_response(response))
            client.client = SimpleNamespace(responses=SimpleNamespace(create=create))
            await client.chat_json(
                [{"role": "system", "content": prompt}, {"role": "user", "content": "{}"}],
                max_tokens=6000,
                temperature=0.2,
                reflection=True,
                response_schema=schema,
            )
            request = create.await_args.kwargs
            self.assertIn(reflection.CHANGE_RULES, request["instructions"])
            self.assertTrue(request["text"]["format"]["strict"])
            sent = request["text"]["format"]["schema"]
            branches = sent["properties"]["changes"]["items"]["anyOf"]
            self.assertEqual(len(branches), 2)
            active, end = (sent["$defs"][b["$ref"].split("/")[-1]] for b in branches)
            self.assertEqual(set(active["properties"]["op"]["enum"]), {"add", "revise"})
            self.assertEqual(end["properties"]["op"]["const"], "end")
            for field in SCOPE:
                for branch in (active, end):
                    self.assertIn(field, branch["required"])
                    self.assertFalse(branch["additionalProperties"])
                    self.assertEqual(branch["properties"][field]["maxLength"], 80)
                spec = active["properties"][field]
                self.assertEqual(spec["minLength"], 1)
                self.assertIsNone(re.search(spec["pattern"], " \t\n　"))
                self.assertIsNotNone(re.fullmatch(spec["pattern"], "再次猜谜时"))
                self.assertNotIn("minLength", end["properties"][field])
                self.assertNotIn("pattern", end["properties"][field])

    def test_blank_or_missing_fields_fail_before_commit_and_log_the_field(self):
        for op in ("add", "revise"):
            for key in SCOPE:
                for value in ("", " \n　", None):
                    with self.subTest(op=op, field=key, value=value):
                        entry = change(1, op=op, target="" if op == "add" else "R1")
                        if value is None:
                            del entry[key]
                        else:
                            entry[key] = value
                        with self.assertRaises(ValidationError):
                            reflection.Changes.model_validate({"changes": [entry]})
                        with self.assertRaises(ValidationError) as caught:
                            daily_life.accept(result(changes=[entry]), {}, [], [], [], {}, 8)
                        with self.assertLogs("dafeiyu", "WARNING") as logged:
                            DailyAttempt("validate", 0, 2).report(1, caught.exception)
                        line = logged.output[0]
                        self.assertIn("rule=reflection_missing_scope", line)
                        self.assertIn(f"field=changes.0.{key} ", line)
                        self.assertNotIn("猜谜", line)

    def test_valid_revise_and_end_still_require_a_real_target_and_new_evidence(self):
        def apply(entry, draft, mid):
            event = dict(id=f"M{mid}", mid=mid, text="猜谜先提示", ts=NOW, speaker="P1")
            return reflection.apply_changes(
                reflection.encode(dict(changes=[entry])), draft, [event], {"P1": "alice"}, NOW, 8
            )

        draft = apply(change(1), [], 1)
        key = draft[0]["id"]
        revised = apply(change(2, op="revise", target=key, effect="一句提示"), draft, 2)
        self.assertEqual(revised[0]["effect"], "一句提示")
        end = change(3, op="end", target=key, cue="", effect="", stop="")
        self.assertEqual(apply(end, revised, 3), [])
        for invalid in (dict(end, target="wrong"), dict(end, evidence=[]), dict(end, target="")):
            with self.assertRaises(ValueError):
                apply(invalid, revised, 3)
        with self.assertRaises(ValueError):
            apply(end, revised, 4)
