import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dafeiyu.repositories.reflection_repo import read
from tests.helpers import container, fact, make_config
from tests.test_daily_life import result
from tests.test_reflection import NOW, change

SECRET = "private-model-secret-私人原文"


class DailyDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = str(Path(tmp.name) / "diagnostics.db")
        config = make_config(path, LONG_TERM_MODEL="fixture", DAILY_LIFE_ENABLED="true")
        with patch("tests.helpers.make_config", return_value=config):
            self.c = container(path)
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation("test-room")
        self.mid = await self.c.message_repo.append_message(
            self.cid, "user", SECRET, sender_open_id="ou_sender_private", ts=NOW - 5
        )

    async def fail(self, response, stage, rule):
        self.c.llm.responses.append(response)
        with self.assertLogs("dafeiyu", "WARNING") as logs:
            self.assertFalse(await self.c.services.daily_life.run(self.cid, NOW))
        self.assertEqual(len(logs.records), 1)
        self.assertIsNone(logs.records[0].exc_info)
        line = logs.output[0]
        self.assertIn("stage=" + stage, line)
        self.assertIn("rule=" + rule, line)
        self.assertIn("step=0 calls=1", line)
        self.assertRegex(line, r"source=dafeiyu\.[a-z_.]+:\d+")
        self.assertNotIn(SECRET, line)
        self.assertNotIn("ou_sender_private", line)
        with self.c.db.connect() as conn:
            job = read(conn, f"life_job:{self.cid}")
            self.assertEqual((job["step"], job["calls"], job["cursor"]), (0, 1, 0))
            self.assertEqual(job["retry"], NOW + self.c.config.reflection["retry_sec"])
            self.assertFalse(read(conn, f"reflection:{self.cid}"))
            self.assertFalse(read(conn, f"public_materials:{self.cid}"))
            self.assertEqual(conn.execute("select count(*) from memories").fetchone()[0], 0)
        self.assertFalse(self.c.feishu.calls)
        return line

    async def test_quote_rule_has_source_but_no_evidence(self):
        line = await self.fail(
            result(cards=[fact("P1", self.mid, SECRET + "不存在", SECRET)]),
            "validate",
            "evidence_quote_mismatch",
        )
        self.assertIn("dafeiyu.domain.consolidation:", line)

    async def test_unknown_pydantic_key_is_not_a_log_field(self):
        raw = json.loads(result())
        raw["creations"][SECRET] = SECRET
        line = await self.fail(json.dumps(raw), "validate", "extra_forbidden")
        self.assertIn("field=creations ", line)

    async def test_bad_schema_value_exposes_only_field_and_index(self):
        raw = result(changes=[change(self.mid, SECRET, kind=SECRET)])
        line = await self.fail(raw, "validate", "literal_error")
        self.assertIn("field=changes.0.kind ", line)

    async def test_untrusted_error_string_never_used_as_a_rule(self):
        with patch.object(
            self.c.llm, "chat_json", side_effect=ValueError("unsupported evidence quote " + SECRET)
        ):
            await self.fail("", "sol", "unknown")

    async def test_malformed_json_reports_position_only(self):
        line = await self.fail('{"aliases":' + SECRET, "validate", "json_invalid")
        self.assertIn("field=position_", line)

    async def test_invalid_date_redacts_dynamic_value(self):
        line = await self.fail(
            result(changes=[change(self.mid, SECRET, earliest=SECRET)]),
            "validate",
            "reflection_date",
        )
        self.assertIn("dafeiyu.domain.reflection:", line)

    async def test_unknown_person_never_logs_lookup_key(self):
        await self.fail(
            result(cards=[fact(SECRET, self.mid, SECRET, SECRET)]), "validate", "proposal_lookup"
        )

    async def test_database_failure_never_advances_or_logs_details(self):
        with patch(
            "dafeiyu.repositories.daily_life_repo.save_materials", side_effect=RuntimeError(SECRET)
        ):
            await self.fail(result(), "checkpoint", "unknown")
