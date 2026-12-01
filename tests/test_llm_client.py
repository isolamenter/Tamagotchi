from __future__ import annotations

import base64
import typing
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

from dafeiyu.config import ROOT_DIR
from dafeiyu.domain.reply import GeneratedReply, reply_json_schema
from dafeiyu.integrations.llm_client import ContentBlockedError, LLMClient, _to_gemini_contents
from tests.helpers import make_config


class CharacterImageTests(unittest.IsolatedAsyncioTestCase):
    def make_client(self, provider):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = provider
        llm.config = replace(make_config(), image_model="fixture-image")
        return llm

    async def test_openai_sends_reference_and_fixed_identity_to_edit_endpoint(self):
        llm = self.make_client("openai")
        reference_bytes = (ROOT_DIR / "dafeiyu/web/character.png").read_bytes()

        async def edit(**kwargs):
            self.assertEqual(kwargs["image"].read(), reference_bytes)
            return SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(b"image"))])

        endpoint = AsyncMock(side_effect=edit)
        generation = AsyncMock()
        llm.client = typing.cast(
            typing.Any, SimpleNamespace(images=SimpleNamespace(edit=endpoint, generate=generation))
        )
        self.assertEqual(await llm.generate_image("在云端滑雪"), b"image")
        prompt = endpoint.call_args.kwargs["prompt"]
        self.assertIn(llm.config.persona["visual"]["prompt"].strip(), prompt)
        self.assertIn("在云端滑雪", prompt)
        generation.assert_not_awaited()

    async def test_gemini_sends_reference_and_same_visual_rules(self):
        llm = self.make_client("gemini")
        generate = AsyncMock(
            return_value=SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"image"))]
                        )
                    )
                ]
            )
        )
        llm._types = SimpleNamespace(
            Part=SimpleNamespace(from_bytes=lambda **kw: kw),
            GenerateContentConfig=SimpleNamespace,
        )
        llm._genai = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
        )
        self.assertEqual(await llm.generate_image("在云端滑雪"), b"image")
        contents = generate.call_args.kwargs["contents"]
        self.assertEqual(
            contents[0],
            {
                "data": (ROOT_DIR / "dafeiyu/web/character.png").read_bytes(),
                "mime_type": "image/png",
            },
        )
        self.assertIn(llm.config.persona["visual"]["prompt"].strip(), contents[1])
        self.assertIn("在云端滑雪", contents[1])

    async def test_unsupported_edit_does_not_retry_as_text_only_generation(self):
        llm = self.make_client("openai")
        edit = AsyncMock(side_effect=RuntimeError("unsupported edit"))
        generate = AsyncMock()
        llm.client = typing.cast(
            typing.Any, SimpleNamespace(images=SimpleNamespace(edit=edit, generate=generate))
        )
        with self.assertLogs("dafeiyu", level="WARNING"):
            self.assertIsNone(await llm.generate_image("在云端滑雪"))
        edit.assert_awaited_once()
        generate.assert_not_awaited()

    async def test_invalid_base64_image_is_rejected(self):
        llm = self.make_client("openai")
        llm.client = typing.cast(
            typing.Any,
            SimpleNamespace(
                images=SimpleNamespace(
                    edit=AsyncMock(
                        return_value=SimpleNamespace(data=[SimpleNamespace(b64_json="!!!!")])
                    )
                )
            ),
        )
        with self.assertLogs("dafeiyu", level="WARNING"):
            self.assertIsNone(await llm.generate_image("在云端滑雪"))

    async def test_missing_image_payload_logs_metadata_without_response_body(self):
        llm = self.make_client("openai")
        response = SimpleNamespace(
            data=[SimpleNamespace(b64_json=None)],
            model_dump=lambda: {"url": "private-signed-image-url"},
        )
        llm.client = typing.cast(
            typing.Any,
            SimpleNamespace(images=SimpleNamespace(edit=AsyncMock(return_value=response))),
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            self.assertIsNone(await llm.generate_image("在云端滑雪"))
        self.assertNotIn("private-signed-image-url", "\n".join(captured.output))


class GeminiContentsTests(unittest.TestCase):
    def test_role_mapping_and_system_merge(self):
        messages = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
            {"role": "system", "content": "state block"},
            {"role": "user", "content": "how are you"},
        ]
        system, contents = _to_gemini_contents(messages)
        self.assertEqual(system, "persona\nstate block")
        self.assertEqual(
            contents,
            [
                {"role": "user", "parts": [{"text": "hello"}]},
                {"role": "model", "parts": [{"text": "hi there"}]},
                {"role": "user", "parts": [{"text": "how are you"}]},
            ],
        )

    def test_no_system_messages(self):
        system, contents = _to_gemini_contents([{"role": "user", "content": "yo"}])
        self.assertEqual(system, "")
        self.assertEqual(contents, [{"role": "user", "parts": [{"text": "yo"}]}])

    def test_missing_content_defaults_empty(self):
        system, contents = _to_gemini_contents([{"role": "user"}])
        self.assertEqual(system, "")
        self.assertEqual(contents, [{"role": "user", "parts": [{"text": ""}]}])


class GeminiSearchTests(unittest.IsolatedAsyncioTestCase):
    def make_client(self, response):
        generate = AsyncMock(return_value=response)
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "gemini"
        llm.config = typing.cast(
            typing.Any,
            SimpleNamespace(
                model_name="gemini-3.1-flash-lite",
                decision_model="fixture-gemini-decision",
                gemini_api_key="fixture-secret",
            ),
        )
        llm._types = SimpleNamespace(
            GenerateContentConfig=SimpleNamespace,
            Tool=SimpleNamespace,
            GoogleSearch=SimpleNamespace,
        )
        llm._genai = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
        )
        return llm, generate

    async def test_search_is_opt_in_and_preserves_json_output(self):
        response = '{"reply_mode":"normal","reply":"查到了"}'
        llm, generate = self.make_client(
            SimpleNamespace(
                text=response,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-response",
            )
        )
        messages = [
            {"role": "system", "content": "输出 JSON"},
            {"role": "user", "content": "今天有什么新闻？"},
        ]

        result = await llm.chat_json(messages, max_tokens=350, temperature=0.5, web_search=True)
        self.assertEqual(result, response)
        request = generate.call_args.kwargs
        self.assertEqual(request["model"], "gemini-3.1-flash-lite")
        config = request["config"]
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual(config.system_instruction, "输出 JSON")
        self.assertEqual(config.max_output_tokens, 350)
        self.assertEqual(len(config.tools), 1)
        self.assertIsNotNone(config.tools[0].google_search)

        await llm.chat_json(messages, max_tokens=128, temperature=0)
        self.assertFalse(hasattr(generate.call_args.kwargs["config"], "tools"))

        await llm.chat_json(messages, max_tokens=128, temperature=0, decision=True)
        self.assertEqual(generate.call_args.kwargs["model"], "fixture-gemini-decision")
        self.assertFalse(hasattr(generate.call_args.kwargs["config"], "tools"))

    async def test_search_extracts_fenced_and_prose_wrapped_json_without_retry(self):
        cases = [
            '```json\n{"reply_mode":"normal","reply":"包起来的"}\n```',
            '参考结果 [1]：\n{"reply_mode":"normal","reply":"带前缀的"}\n完毕',
        ]
        expected = [
            '{"reply_mode":"normal","reply":"包起来的"}',
            '{"reply_mode":"normal","reply":"带前缀的"}',
        ]
        for raw, want in zip(cases, expected, strict=True):
            with self.subTest(raw=raw):
                llm, generate = self.make_client(
                    SimpleNamespace(
                        text=raw,
                        candidates=[SimpleNamespace(finish_reason="STOP")],
                        usage_metadata=None,
                        prompt_feedback=None,
                        response_id="fixture-wrapped",
                    )
                )
                result = await llm.chat_json(
                    [{"role": "user", "content": "查一下"}],
                    max_tokens=350,
                    temperature=0.5,
                    web_search=True,
                )
                self.assertEqual(result, want)
                self.assertEqual(generate.await_count, 1)

    async def test_search_non_json_retries_once_without_search(self):
        fallback_json = '{"reply_mode":"normal","reply":"重试成功"}'
        llm, generate = self.make_client(None)
        generate.side_effect = [
            SimpleNamespace(
                text="今天天气晴朗，没有 JSON 格式 [1]",
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-plain",
            ),
            SimpleNamespace(
                text=fallback_json,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-retry",
            ),
        ]
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            result = await llm.chat_json(
                [{"role": "user", "content": "今天天气怎么样"}],
                max_tokens=350,
                temperature=0.5,
                web_search=True,
            )
        self.assertEqual(result, fallback_json)
        self.assertEqual(generate.await_count, 2)
        self.assertTrue(hasattr(generate.call_args_list[0].kwargs["config"], "tools"))
        self.assertFalse(hasattr(generate.call_args_list[1].kwargs["config"], "tools"))
        self.assertIn("retrying without web_search", "\n".join(captured.output))

    async def test_search_non_json_stops_after_one_retry(self):
        llm, generate = self.make_client(None)
        generate.side_effect = [
            SimpleNamespace(
                text="第一次非 JSON",
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-1",
            ),
            SimpleNamespace(
                text="第二次仍非 JSON",
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-2",
            ),
        ]
        with self.assertLogs("dafeiyu", level="WARNING"):
            result = await llm.chat_json(
                [{"role": "user", "content": "你好"}],
                max_tokens=350,
                temperature=0.5,
                web_search=True,
            )
        self.assertEqual(result, "第二次仍非 JSON")
        self.assertEqual(generate.await_count, 2)

    async def test_truncation_logs_finish_usage_json_error_and_capped_preview(self):
        response = '{"reply":"private response'
        llm, _ = self.make_client(
            SimpleNamespace(
                text=response,
                candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=900,
                    candidates_token_count=350,
                    thoughts_token_count=0,
                    total_token_count=1250,
                ),
                prompt_feedback=None,
                response_id="fixture-truncated",
            )
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            result = await llm.chat_json(
                [{"role": "user", "content": "private request"}],
                max_tokens=350,
                temperature=0.5,
            )
        self.assertEqual(result, response)
        logs = "\n".join(captured.output)
        for value in [
            "MAX_TOKENS",
            "output_tokens=350",
            "max_output_tokens=350",
            "prompt_tokens=900",
            "thought_tokens=0",
            "total_tokens=1250",
            "Unterminated string",
            "position=",
            "fixture-truncated",
            "part_kinds=[]",
            "search_queries=0",
            "grounding_chunks=0",
            "finish_messages=[]",
            'preview=\'{"reply":"private response\'',
        ]:
            self.assertIn(value, logs)
        self.assertNotIn("private request", logs)

    async def test_non_json_logs_candidate_metadata_and_truncates_preview(self):
        response = ("A" * 210) + "TAIL_SHOULD_NOT_APPEAR"
        llm, _ = self.make_client(
            SimpleNamespace(
                text=response,
                candidates=[
                    SimpleNamespace(
                        finish_reason="STOP",
                        finish_message="stop_msg",
                        grounding_metadata=SimpleNamespace(
                            web_search_queries=["q1"],
                            grounding_chunks=[{}, {}],
                        ),
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(thought=True),
                                SimpleNamespace(text=response),
                            ]
                        ),
                    )
                ],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-non-json",
            )
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            result = await llm.chat_json(
                [{"role": "user", "content": "private request"}],
                max_tokens=350,
                temperature=0.5,
            )
        self.assertEqual(result, response)
        logs = "\n".join(captured.output)
        for value in [
            "part_kinds=['thought', 'text']",
            "search_queries=1",
            "grounding_chunks=2",
            "finish_messages=['stop_msg']",
            f"chars={len(response)}",
            f"preview={'A' * 200!r}",
        ]:
            self.assertIn(value, logs)
        self.assertNotIn("TAIL_SHOULD_NOT_APPEAR", logs)
        self.assertNotIn("private request", logs)

    async def test_valid_json_logs_empty_preview_without_response_content(self):
        response = '{"reply_mode":"normal","reply":"秘密回复正文"}'
        llm, _ = self.make_client(
            SimpleNamespace(
                text=response,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-ok",
            )
        )
        with self.assertLogs("dafeiyu", level="INFO") as captured:
            result = await llm.chat_json(
                [{"role": "user", "content": "private request"}],
                max_tokens=350,
                temperature=0.5,
            )
        self.assertEqual(result, response)
        logs = "\n".join(captured.output)
        self.assertIn("preview=''", logs)
        self.assertNotIn("秘密回复正文", logs)
        self.assertNotIn("private request", logs)

    async def test_openai_non_json_logs_capped_preview(self):
        raw = ("X" * 210) + "TAIL_HIDDEN"

        class Completions:
            async def create(self, **_kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content=raw),
                        )
                    ]
                )

        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = typing.cast(typing.Any, SimpleNamespace(model_name="openai-test"))
        llm.client = typing.cast(
            typing.Any, SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            result = await llm.chat_json([], max_tokens=128, temperature=0)
        self.assertEqual(result, raw)
        logs = "\n".join(captured.output)
        self.assertIn("openai non-json response", logs)
        self.assertIn(f"chars={len(raw)}", logs)
        self.assertIn(f"preview={'X' * 200!r}", logs)
        self.assertNotIn("TAIL_HIDDEN", logs)

    async def test_blocked_empty_response_logs_block_reason_without_retrying(self):
        llm, generate = self.make_client(
            SimpleNamespace(
                text=None,
                candidates=None,
                usage_metadata=None,
                prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
                response_id=None,
            )
        )
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            with self.assertRaises(ContentBlockedError) as raised:
                await llm.chat_json([], max_tokens=1200, temperature=0.5, web_search=True)
        self.assertEqual(raised.exception.block_reason, "SAFETY")
        self.assertEqual(generate.await_count, 1)
        logs = "\n".join(captured.output)
        self.assertIn("block_reason=SAFETY", logs)
        self.assertIn("chars=0", logs)
        self.assertIn("Expecting value", logs)

    async def test_search_prose_fallback_accepts_clean_prose_and_retries_broken_json(self):
        schema = reply_json_schema()
        llm, generate = self.make_client(
            SimpleNamespace(
                text="今天降温了，记得多穿点外套。",
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
                prompt_feedback=None,
                response_id="fixture-prose",
            )
        )
        result = await llm.chat_json(
            [{"role": "user", "content": "天气怎么样"}],
            max_tokens=350,
            temperature=0.5,
            web_search=True,
            response_schema=schema,
            search_prose_fallback=GeneratedReply.wrap_plain_text,
        )
        self.assertEqual(generate.await_count, 1)
        self.assertFalse(hasattr(generate.call_args.kwargs["config"], "response_json_schema"))
        parsed = GeneratedReply.parse(result)
        self.assertEqual(parsed.text, "今天降温了，记得多穿点外套。")
        self.assertEqual(parsed.mode, "normal")

        llm.config = replace(
            make_config(), model_name="gemini-3.5-flash-lite", gemini_api_key="fixture-secret"
        )
        retry_json = '{"reply_mode":"normal","reply":"重试成功","meme_tag":"","meme_evidence":""}'
        for broken in ('{"reply":"半截', '```json\n{"reply":"半截', "带了 \"reply_mode\" 的残片"):
            with self.subTest(broken=broken):
                generate.reset_mock()
                generate.side_effect = [
                    SimpleNamespace(
                        text=broken,
                        candidates=[SimpleNamespace(finish_reason="STOP")],
                        usage_metadata=None,
                        prompt_feedback=None,
                        response_id="fixture-broken",
                    ),
                    SimpleNamespace(
                        text=retry_json,
                        candidates=[SimpleNamespace(finish_reason="STOP")],
                        usage_metadata=None,
                        prompt_feedback=None,
                        response_id="fixture-retry",
                    ),
                ]
                with self.assertLogs("dafeiyu", level="WARNING"):
                    retried = await llm.chat_json(
                        [
                            {
                                "role": "system",
                                "content": "输出 JSON\n" + llm.config.web_search_prompt,
                            },
                            {"role": "user", "content": "你好"},
                        ],
                        max_tokens=350,
                        temperature=0.5,
                        web_search=True,
                        response_schema=schema,
                        search_prose_fallback=GeneratedReply.wrap_plain_text,
                    )
                self.assertEqual(retried, retry_json)
                self.assertEqual(generate.await_count, 2)
                retry_cfg = generate.call_args_list[1].kwargs["config"]
                self.assertEqual(retry_cfg.response_json_schema, schema)
                self.assertNotIn(llm.config.web_search_prompt, retry_cfg.system_instruction)

    async def test_api_error_logs_status_and_redacts_key_then_propagates(self):
        llm, generate = self.make_client(None)
        error = RuntimeError("fixture error")
        error.code = 429
        error.status = "RESOURCE_EXHAUSTED"
        error.message = "Quota exceeded for fixture-secret"
        generate.side_effect = error
        with self.assertLogs("dafeiyu", level="WARNING") as captured:
            with self.assertRaises(RuntimeError) as raised:
                await llm.chat_json([], max_tokens=1200, temperature=0.5)
        self.assertIs(raised.exception, error)
        logs = "\n".join(captured.output)
        self.assertIn("code=429", logs)
        self.assertIn("RESOURCE_EXHAUSTED", logs)
        self.assertIn("Quota exceeded", logs)
        self.assertIn("[REDACTED]", logs)
        self.assertNotIn("fixture-secret", logs)

    async def test_search_on_unsupported_provider_is_rejected(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        with self.assertRaisesRegex(ValueError, "Gemini"):
            await llm.chat_json([], max_tokens=350, temperature=0.5, web_search=True)


class EmbeddingBatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_batch_preserves_order_and_single_reuses_it(self):
        calls = []

        class Embeddings:
            async def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(embedding=[1.0, 0.0]),
                        SimpleNamespace(embedding=[0.0, 1.0]),
                    ]
                )

        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = typing.cast(typing.Any, SimpleNamespace(embed_model="embed-test"))
        llm.client = typing.cast(typing.Any, SimpleNamespace(embeddings=Embeddings()))
        vectors = await llm.embed_texts(["first", "second"])
        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(calls[0]["input"], ["first", "second"])

        async def one(texts, *, purpose=""):
            self.assertEqual(texts, ["single"])
            return [[3.0, 4.0]]

        llm.embed_texts = one
        self.assertEqual(await llm.embed_text("single"), [3.0, 4.0])

    async def test_gemini_sets_retrieval_task_type(self):
        calls = []

        class EmbedContentConfig:
            def __init__(self, **kwargs):
                self.task_type = kwargs.get("task_type")

        class Models:
            async def embed_content(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    embeddings=[
                        SimpleNamespace(values=[1.0]),
                        SimpleNamespace(values=[2.0]),
                    ]
                )

        llm = LLMClient.__new__(LLMClient)
        llm.provider = "gemini"
        llm.config = typing.cast(typing.Any, SimpleNamespace(embed_model="gemini-embedding-001"))
        llm._types = SimpleNamespace(EmbedContentConfig=EmbedContentConfig)
        llm._genai = SimpleNamespace(aio=SimpleNamespace(models=Models()))
        vectors = await llm.embed_texts(["doc one", "doc two"], purpose="retrieval_document")
        self.assertEqual(vectors, [[1.0], [2.0]])
        self.assertEqual(calls[0]["contents"], ["doc one", "doc two"])
        self.assertEqual(calls[0]["config"].task_type, "RETRIEVAL_DOCUMENT")

    async def test_embedding2_keeps_documents_separate_and_formats_retrieval_inputs(self):
        embed = AsyncMock(
            return_value=SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 0.0]), SimpleNamespace(values=[0.0, 1.0])]
            )
        )
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "gemini"
        llm.config = typing.cast(typing.Any, SimpleNamespace(embed_model="gemini-embedding-2"))
        llm._types = SimpleNamespace(Content=SimpleNamespace, Part=SimpleNamespace)
        llm._genai = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(embed_content=embed))
        )
        vectors = await llm.embed_texts(["doc one", "doc two"], purpose="retrieval_document")
        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        request = embed.call_args.kwargs
        self.assertIsNone(request["config"])
        self.assertEqual(
            [content.parts[0].text for content in request["contents"]],
            ["title: none | text: doc one", "title: none | text: doc two"],
        )
        embed.return_value = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])
        self.assertEqual(await llm.embed_text("find this", purpose="retrieval_query"), [1.0, 0.0])
        self.assertEqual(
            embed.call_args.kwargs["contents"][0].parts[0].text,
            "task: search result | query: find this",
        )

    async def test_empty_and_count_mismatch_fail_closed(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = typing.cast(typing.Any, SimpleNamespace(embed_model="embed-test"))

        class Embeddings:
            async def create(self, **_kwargs):
                return SimpleNamespace(data=[])

        llm.client = typing.cast(typing.Any, SimpleNamespace(embeddings=Embeddings()))
        self.assertEqual(await llm.embed_texts([]), [])
        self.assertIsNone(await llm.embed_texts(["valid", ""]))
        self.assertIsNone(await llm.embed_texts(["valid"]))


class DescribeImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_caption_and_decision_use_selected_model_options(self):
        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = replace(
            make_config(), model_name="gpt-6-luna", decision_model="fixture-decision"
        )
        create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"ok": true}'),
                    )
                ]
            )
        )
        llm.client = typing.cast(
            typing.Any, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        )

        await llm.chat_json([], max_tokens=256, temperature=0.5)
        await llm.describe_image(b"\xff\xd8synthetic")

        chat, caption = (call.kwargs for call in create.await_args_list)
        self.assertEqual(chat["max_completion_tokens"], 256)
        self.assertEqual(caption["max_completion_tokens"], llm.caption_max_tokens)
        for request in (chat, caption):
            self.assertEqual(request["reasoning_effort"], "low")
            self.assertNotIn("max_tokens", request)
            self.assertNotIn("temperature", request)
            self.assertEqual(request["model"], "gpt-6-luna")

        await llm.chat_json([], max_tokens=128, temperature=0, decision=True)
        decision = create.call_args.kwargs
        self.assertEqual(decision["model"], "fixture-decision")
        self.assertEqual(decision["max_tokens"], 128)
        self.assertEqual(decision["temperature"], 0)
        self.assertNotIn("reasoning_effort", decision)

        llm.config = replace(llm.config, model_name="fixture-chat", decision_model="gpt-6-luna")
        await llm.chat_json([], max_tokens=128, temperature=0, decision=True)
        decision = create.call_args.kwargs
        self.assertEqual(decision["model"], "gpt-6-luna")
        self.assertEqual(decision["reasoning_effort"], "low")
        self.assertEqual(decision["max_completion_tokens"], 128)
        self.assertNotIn("temperature", decision)
        self.assertNotIn("max_tokens", decision)

    async def test_openai_sends_data_url_and_returns_caption(self):
        seen = {}

        class Completions:
            async def create(self, **kwargs):
                seen.update(kwargs)
                from types import SimpleNamespace

                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=" 一只猫 "))]
                )

        class Chat:
            completions = Completions()

        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = typing.cast(typing.Any, SimpleNamespace(model_name="m"))
        llm.client = typing.cast(typing.Any, SimpleNamespace(chat=Chat()))
        caption = await llm.describe_image(b"\x89PNG\r\n\x1a\nxxx")
        self.assertEqual(caption, "一只猫")
        parts = seen["messages"][0]["content"]
        img = next(p for p in parts if p["type"] == "image_url")
        self.assertTrue(img["image_url"]["url"].startswith("data:image/png;base64,"))

    async def test_openai_failure_returns_none(self):
        class Completions:
            async def create(self, **kwargs):
                raise RuntimeError("boom")

        class Chat:
            completions = Completions()

        llm = LLMClient.__new__(LLMClient)
        llm.provider = "openai"
        llm.config = typing.cast(typing.Any, SimpleNamespace(model_name="m"))
        llm.client = typing.cast(typing.Any, SimpleNamespace(chat=Chat()))
        self.assertIsNone(await llm.describe_image(b"\xff\xd8fake"))
        self.assertIsNone(await llm.describe_image(b""))


if __name__ == "__main__":
    unittest.main()
