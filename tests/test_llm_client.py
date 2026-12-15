from __future__ import annotations

import base64
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

from dafeiyu.domain.reply import GeneratedReply, reply_json_schema
from dafeiyu.integrations.llm_client import (
    ContentBlockedError,
    LLMClient,
    _normalize_strict_schema,
    _to_responses_input,
)
from tests.helpers import make_config


def make_response(
    text: str = '{"reply_mode": "normal", "reply": "ok"}',
    *,
    response_id: str = "resp_1",
    status: str = "completed",
    incomplete_reason: str | None = None,
    refusal: str | None = None,
    search_calls: int = 0,
    cached_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    error_code: str | None = None,
):
    output = [SimpleNamespace(type="web_search_call") for _ in range(search_calls)]
    if refusal is not None:
        output.append(
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="refusal", refusal=refusal)],
            )
        )
    elif text:
        output.append(
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        )
    usage = SimpleNamespace(
        input_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )
    return SimpleNamespace(
        id=response_id,
        status=status,
        incomplete_details=(
            SimpleNamespace(reason=incomplete_reason) if incomplete_reason else None
        ),
        error=SimpleNamespace(code=error_code) if error_code else None,
        output_text=text if refusal is None else "",
        output=output,
        usage=usage,
    )


class CharacterImageTests(unittest.IsolatedAsyncioTestCase):
    def make_client(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = replace(make_config(), image_model="fixture-image")
        llm.caption_max_tokens = 256
        llm.caption_temperature = 0.2
        return llm

    async def test_openai_sends_reference_and_fixed_identity_to_edit_endpoint(self):
        llm = self.make_client()
        png = base64.b64encode(b"\x89PNG\r\n\x1a\nimg").decode()
        captured = {}

        async def edit(**kwargs):
            captured["model"] = kwargs["model"]
            captured["prompt"] = kwargs["prompt"]
            captured["reference"] = kwargs["image"].read()
            return SimpleNamespace(data=[SimpleNamespace(b64_json=png)])

        llm.client = SimpleNamespace(images=SimpleNamespace(edit=edit))
        result = await llm.generate_image("大肥鱼在云朵餐桌旁抱着饭碗打盹")
        self.assertEqual(result, b"\x89PNG\r\n\x1a\nimg")
        self.assertEqual(captured["model"], "fixture-image")
        self.assertIn("鲸鳍耳", captured["prompt"])
        self.assertIn("蓝白女仆裙", captured["prompt"])
        self.assertIn("没有人类耳廓", captured["prompt"])
        self.assertIn("云朵餐桌旁抱着饭碗打盹", captured["prompt"])
        self.assertTrue(captured["reference"].startswith(b"\x89PNG"))

    async def test_unsupported_edit_does_not_retry_as_text_only_generation(self):
        llm = self.make_client()
        generate = AsyncMock()
        llm.client = SimpleNamespace(
            images=SimpleNamespace(
                edit=AsyncMock(side_effect=RuntimeError("unsupported")),
                generate=generate,
            )
        )
        self.assertIsNone(await llm.generate_image("梦里吃白米饭"))
        generate.assert_not_called()

    async def test_invalid_base64_image_is_rejected(self):
        llm = self.make_client()
        llm.client = SimpleNamespace(
            images=SimpleNamespace(
                edit=AsyncMock(return_value=SimpleNamespace(data=[SimpleNamespace(b64_json="***")]))
            )
        )
        self.assertIsNone(await llm.generate_image("梦里吃白米饭"))

    async def test_missing_image_payload_logs_metadata_without_response_body(self):
        llm = self.make_client()
        llm.client = SimpleNamespace(
            images=SimpleNamespace(
                edit=AsyncMock(return_value=SimpleNamespace(data=[SimpleNamespace(b64_json="")]))
            )
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            self.assertIsNone(await llm.generate_image("梦里吃白米饭"))
        self.assertIn("no b64_json", "\n".join(captured.output))


class ResponsesHelperTests(unittest.TestCase):
    def test_to_responses_input_splits_leading_system_and_tail_developer(self):
        messages = [
            {"role": "system", "content": "persona"},
            {"role": "system", "content": "json rules"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            {"role": "system", "content": "recall + time"},
            {"role": "user", "content": "next"},
        ]
        instructions, items = _to_responses_input(messages)
        self.assertEqual(instructions, "persona\njson rules")
        self.assertEqual(
            items,
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"},
                {"role": "developer", "content": "recall + time"},
                {"role": "user", "content": "next"},
            ],
        )

    def test_no_system_messages(self):
        instructions, items = _to_responses_input([{"role": "user", "content": "yo"}])
        self.assertIsNone(instructions)
        self.assertEqual(items, [{"role": "user", "content": "yo"}])

    def test_normalize_strict_schema_enforces_additional_properties_and_required(self):
        raw = {
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}, "y": {"type": "string"}},
                        "required": ["x"],
                    },
                },
            },
            "required": ["a"],
        }
        strict = _normalize_strict_schema(raw)
        self.assertFalse(strict["additionalProperties"])
        self.assertEqual(strict["required"], ["a", "b"])
        item_schema = strict["properties"]["b"]["items"]
        self.assertFalse(item_schema["additionalProperties"])
        self.assertEqual(item_schema["required"], ["x", "y"])


class ResponsesClientTests(unittest.IsolatedAsyncioTestCase):
    def make_client(self, **config_overrides):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.caption_max_tokens = 256
        llm.caption_temperature = 0.2
        llm.config = replace(make_config(), **config_overrides)
        return llm

    async def test_chat_json_uses_responses_api_with_strict_schema_cache_and_search(self):
        llm = self.make_client(
            model_name="gpt-5.4",
            web_search_context_size="medium",
            prompt_cache_retention="24h",
        )
        create = AsyncMock(
            return_value=make_response(
                '{"reply_mode": "normal", "reply": "查到了，今天晴"}',
                search_calls=1,
                cached_tokens=1200,
            )
        )
        llm.client = SimpleNamespace(responses=SimpleNamespace(create=create))

        with self.assertLogs("dafeiyu", level="INFO") as captured:
            out = await llm.chat_json(
                [
                    {"role": "system", "content": "static system"},
                    {"role": "user", "content": "今天天气怎么样"},
                ],
                max_tokens=800,
                temperature=0.7,
                web_search=True,
                response_schema=reply_json_schema(),
                prompt_cache_key="dafeiyu:reply:1",
            )

        self.assertEqual(out, '{"reply_mode": "normal", "reply": "查到了，今天晴"}')
        req = create.await_args.kwargs
        self.assertEqual(req["model"], "gpt-5.4")
        self.assertEqual(req["instructions"], "static system")
        self.assertEqual(req["input"], [{"role": "user", "content": "今天天气怎么样"}])
        self.assertIs(req["store"], False)
        self.assertEqual(req["max_output_tokens"], 800)
        self.assertEqual(req["temperature"], 0.7)
        self.assertEqual(req["prompt_cache_key"], "dafeiyu:reply:1")
        self.assertEqual(req["prompt_cache_retention"], "24h")
        self.assertEqual(req["tools"], [{"type": "web_search", "search_context_size": "medium"}])
        self.assertEqual(req["text"]["format"]["type"], "json_schema")
        self.assertIs(req["text"]["format"]["strict"], True)
        self.assertFalse(req["text"]["format"]["schema"]["additionalProperties"])
        logs = "\n".join(captured.output)
        self.assertIn("search_calls=1", logs)
        self.assertIn("cached_tokens=1200", logs)

    async def test_reasoning_effort_omits_temperature_and_uses_decision_model(self):
        llm = self.make_client(
            model_name="gpt-6-luna",
            decision_model="gpt-5-mini",
            decision_reasoning_effort="low",
        )
        create = AsyncMock(return_value=make_response('{"ok": true}'))
        llm.client = SimpleNamespace(responses=SimpleNamespace(create=create))

        await llm.chat_json(
            [{"role": "user", "content": "ping"}],
            max_tokens=200,
            temperature=0.5,
            decision=True,
        )
        req = create.await_args.kwargs
        self.assertEqual(req["model"], "gpt-5-mini")
        self.assertEqual(req["reasoning"], {"effort": "low"})
        self.assertNotIn("temperature", req)
        self.assertEqual(req["text"], {"format": {"type": "json_object"}})

    async def test_incomplete_max_output_tokens_raises_runtime_error(self):
        llm = self.make_client()
        llm.client = SimpleNamespace(
            responses=SimpleNamespace(
                create=AsyncMock(
                    return_value=make_response(
                        '{"reply_mode": "normal"',
                        status="incomplete",
                        incomplete_reason="max_output_tokens",
                    )
                )
            )
        )
        with self.assertRaisesRegex(RuntimeError, "token limit"):
            await llm.chat_json(
                [{"role": "user", "content": "hi"}], max_tokens=64, temperature=0.5
            )

    async def test_content_filter_and_refusal_raise_content_blocked(self):
        llm = self.make_client()
        for resp in (
            make_response("", status="incomplete", incomplete_reason="content_filter"),
            make_response("", refusal="cannot comply"),
        ):
            llm.client = SimpleNamespace(
                responses=SimpleNamespace(create=AsyncMock(return_value=resp))
            )
            with self.assertRaises(ContentBlockedError):
                await llm.chat_json(
                    [{"role": "user", "content": "hi"}], max_tokens=64, temperature=0.5
                )

    async def test_search_prose_fallback_wraps_clean_prose_only(self):
        llm = self.make_client()
        llm.client = SimpleNamespace(
            responses=SimpleNamespace(
                create=AsyncMock(return_value=make_response("今天北京晴转多云，最高 12 度。"))
            )
        )
        result = await llm.chat_json(
            [{"role": "user", "content": "北京天气"}],
            max_tokens=200,
            temperature=0.5,
            web_search=True,
            search_prose_fallback=GeneratedReply.wrap_plain_text,
        )
        parsed = GeneratedReply.parse(result)
        self.assertEqual(parsed.mode, "normal")
        self.assertEqual(parsed.text, "今天北京晴转多云，最高 12 度。")

    async def test_non_json_logs_capped_preview(self):
        llm = self.make_client()
        llm.client = SimpleNamespace(
            responses=SimpleNamespace(create=AsyncMock(return_value=make_response("x" * 500)))
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            out = await llm.chat_json(
                [{"role": "user", "content": "hi"}], max_tokens=64, temperature=0.5
            )
        self.assertEqual(out, "x" * 500)
        logs = "\n".join(captured.output)
        self.assertIn("chars=500", logs)
        self.assertNotIn("x" * 250, logs)


class EmbeddingBatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_batch_preserves_order_and_single_reuses_it(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = replace(make_config(), embed_model="text-embedding-3-small")
        create = AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    SimpleNamespace(embedding=[1.0, 0.0]),
                    SimpleNamespace(embedding=[0.0, 1.0]),
                ]
            )
        )
        llm.client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        vectors = await llm.embed_texts(["a", "b"], purpose="retrieval_document")
        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        create.assert_awaited_once_with(model="text-embedding-3-small", input=["a", "b"])

        create.reset_mock()
        create.return_value = SimpleNamespace(data=[SimpleNamespace(embedding=[0.5, 0.5])])
        vec = await llm.embed_text("hello", purpose="retrieval_query")
        self.assertEqual(vec, [0.5, 0.5])

    async def test_empty_and_count_mismatch_fail_closed(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = replace(make_config(), embed_model="text-embedding-3-small")
        llm.client = SimpleNamespace(
            embeddings=SimpleNamespace(
                create=AsyncMock(
                    return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0])])
                )
            )
        )
        self.assertEqual(await llm.embed_texts([]), [])
        self.assertIsNone(await llm.embed_texts(["   "]))
        self.assertIsNone(await llm.embed_texts(["a", "b"]))


class DescribeImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_caption_uses_responses_input_image(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.caption_max_tokens = 256
        llm.caption_temperature = 0.2
        llm.config = replace(make_config(), model_name="gpt-5.4")
        create = AsyncMock(return_value=make_response("一只蓝白小鲸鱼"))
        llm.client = SimpleNamespace(responses=SimpleNamespace(create=create))

        caption = await llm.caption_image(b"\x89PNGdata", mime_type="image/png")
        self.assertEqual(caption, "一只蓝白小鲸鱼")
        req = create.await_args.kwargs
        self.assertEqual(req["model"], "gpt-5.4")
        self.assertIs(req["store"], False)
        parts = req["input"][0]["content"]
        self.assertEqual(parts[0]["type"], "input_text")
        self.assertEqual(parts[1]["type"], "input_image")
        self.assertTrue(parts[1]["image_url"].startswith("data:image/png;base64,"))

    async def test_caption_failure_returns_none(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.caption_max_tokens = 256
        llm.caption_temperature = 0.2
        llm.config = make_config()
        llm.client = SimpleNamespace(
            responses=SimpleNamespace(create=AsyncMock(side_effect=RuntimeError("boom")))
        )
        self.assertIsNone(await llm.caption_image(b"img"))
