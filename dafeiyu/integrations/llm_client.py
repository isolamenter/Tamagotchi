from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
from collections.abc import Callable

from openai import AsyncOpenAI

from dafeiyu.config import ROOT_DIR, AppConfig

log = logging.getLogger("dafeiyu")
_JSON_REPLY_MARKERS = ('"reply_mode"', '"reply"', '"meme_tag"', '"meme_evidence"')


class ContentBlockedError(RuntimeError):
    """Raised when the model refuses or blocks generation via content filter."""

    def __init__(self, block_reason: str):
        super().__init__(block_reason)
        self.block_reason = block_reason


def _extract_json_text(text: str) -> tuple[str, str]:
    """从模型输出中提取 JSON 对象文本；无法提取时返回原文与首个解码错误。"""
    stripped = (text or "").strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return stripped, ""
    except json.JSONDecodeError as exc:
        first_error = f"{exc.msg}; line={exc.lineno} column={exc.colno} position={exc.pos}"
    else:
        first_error = "Expected a JSON object"

    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            inner = "\n".join(lines[1:-1]).strip()
            try:
                if isinstance(json.loads(inner), dict):
                    return inner, ""
            except json.JSONDecodeError:
                pass

    decoder = json.JSONDecoder()
    idx = stripped.find("{")
    while idx != -1:
        try:
            parsed, end = decoder.raw_decode(stripped, idx)
        except json.JSONDecodeError:
            idx = stripped.find("{", idx + 1)
            continue
        if isinstance(parsed, dict):
            return stripped[idx:end], ""
        idx = stripped.find("{", idx + 1)

    return stripped, first_error


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except json.JSONDecodeError:
        return False


def _is_clean_prose(raw_text: str, *, status: str | None) -> bool:
    """Return True only when raw_text is complete natural-language prose without JSON fragments."""
    stripped = (raw_text or "").strip()
    if not stripped or (status and status != "completed"):
        return False
    if stripped.startswith(("{", "[", "```")):
        return False
    return not any(marker in stripped for marker in _JSON_REPLY_MARKERS)


def _normalize_strict_schema(schema: dict) -> dict:
    """Recursively normalize a JSON Schema dict for OpenAI Responses strict mode.

    OpenAI strict mode requires every object schema to set `additionalProperties: False`
    and list every key in `properties` under `required`.
    """
    out = dict(schema)
    if "$defs" in out:
        out["$defs"] = {k: _normalize_strict_schema(v) for k, v in out["$defs"].items()}
    out.pop("default", None)
    schema_type = out.get("type")
    if schema_type == "object" or "properties" in out:
        props = out.get("properties")
        if isinstance(props, dict):
            out["properties"] = {
                key: _normalize_strict_schema(val) if isinstance(val, dict) else val
                for key, val in props.items()
            }
            out["required"] = list(out["properties"].keys())
        out["additionalProperties"] = False
    if isinstance(out.get("items"), dict):
        out["items"] = _normalize_strict_schema(out["items"])
    for combinator in ("anyOf", "oneOf", "allOf"):
        if isinstance(out.get(combinator), list):
            out[combinator] = [
                _normalize_strict_schema(branch) if isinstance(branch, dict) else branch
                for branch in out[combinator]
            ]
    return out


def _to_responses_input(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """把内部消息列表拆分为 OpenAI Responses API 的 (instructions, input)。

    - 前置连续的 role=system 消息合并为静态 instructions，便于命中长时 Prompt Cache。
    - 出现在对话历史之后的 role=system 消息保留在原位并转为 role=developer，避免稀释尾部引导或破坏前缀缓存。
    """
    instructions_parts: list[str] = []
    input_items: list[dict] = []
    leading_system = True
    for idx, msg in enumerate(messages):
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        has_more = idx < len(messages) - 1
        if leading_system and role == "system" and has_more:
            if content:
                instructions_parts.append(content)
            continue
        leading_system = False
        if role == "system":
            if content:
                input_items.append({"role": "developer", "content": content})
        else:
            input_items.append({"role": role, "content": content})
    instructions = "\n".join(instructions_parts) if instructions_parts else None
    return instructions, input_items


def _extract_response_details(resp) -> tuple[str, str | None, int]:
    """从 Responses API 返回对象提取 (raw_text, refusal_reason, web_search_calls)。"""
    refusal_reason: str | None = None
    search_calls = 0
    collected_text: list[str] = []
    for item in getattr(resp, "output", None) or ():
        item_type = getattr(item, "type", None)
        if item_type == "web_search_call":
            search_calls += 1
        elif item_type == "message":
            for part in getattr(item, "content", None) or ():
                part_type = getattr(part, "type", None)
                if part_type == "refusal":
                    refusal_reason = getattr(part, "refusal", None) or "refusal"
                elif part_type == "output_text":
                    text = getattr(part, "text", None)
                    if text:
                        collected_text.append(text)
    output_text = getattr(resp, "output_text", None)
    if isinstance(output_text, str) and output_text:
        raw_text = output_text.strip()
    else:
        raw_text = "".join(collected_text).strip()
    return raw_text, refusal_reason, search_calls


class LLMClient:
    """统一的 OpenAI Responses / Embeddings / Images LLM 门面。"""

    def __init__(self, config: AppConfig):
        self.config = config
        self.provider = config.llm_provider
        self.caption_max_tokens = 256
        self.caption_temperature = 0.2
        self.client = AsyncOpenAI(
            base_url=config.openai_base_url,
            api_key=config.openai_api_key,
        )

    async def close(self) -> None:
        await self.client.close()

    async def embed_texts(self, texts: list[str], *, purpose: str = "") -> list[list[float]] | None:
        normalized = [(text or "").strip() for text in texts]
        if not normalized:
            return []
        if any(not text for text in normalized):
            return None
        try:
            resp = await self.client.embeddings.create(
                model=self.config.embed_model,
                input=normalized,
            )
            vectors = [list(item.embedding) for item in resp.data]
            if len(vectors) != len(normalized):
                log.error(
                    "embedding response count mismatch: requested=%d returned=%d",
                    len(normalized),
                    len(vectors),
                )
                return None
            if any(
                not vector or not all(math.isfinite(value) for value in vector) or not any(vector)
                for vector in vectors
            ):
                log.warning("Embedding response contained an invalid vector")
                return None
            return vectors
        except Exception as exc:
            log.warning(
                "batch embed failed count=%d total_len=%d purpose=%s error=%s",
                len(normalized),
                sum(len(text) for text in normalized),
                purpose or "default",
                type(exc).__name__,
            )
            return None

    async def embed_text(self, text: str, *, purpose: str = "") -> list[float] | None:
        text = (text or "").strip()
        if not text:
            return None
        vectors = await self.embed_texts([text], purpose=purpose)
        return vectors[0] if vectors else None

    def _responses_options(
        self,
        model_name: str,
        max_tokens: int,
        temperature: float,
        *,
        decision: bool = False,
        prompt_cache_key: str | None = None,
    ) -> dict:
        opts: dict = {
            "max_output_tokens": max_tokens,
            "store": False,
        }
        effort = (
            getattr(self.config, "decision_reasoning_effort", "")
            if decision
            else getattr(self.config, "reply_reasoning_effort", "")
        )
        if not effort and model_name == "gpt-6-luna":
            effort = "low"
        if effort:
            opts["reasoning"] = {"effort": effort}
            if effort == "none":
                opts["temperature"] = temperature
        else:
            opts["temperature"] = temperature
        if prompt_cache_key:
            opts["prompt_cache_key"] = prompt_cache_key
        retention = getattr(self.config, "prompt_cache_retention", "")
        if retention:
            opts["prompt_cache_retention"] = retention
        return opts

    async def chat_json(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float,
        decision: bool = False,
        reflection: bool = False,
        web_search: bool = False,
        response_schema: dict | None = None,
        search_prose_fallback: Callable[[str], str] | None = None,
        prompt_cache_key: str | None = None,
    ) -> str:
        model_name = self.config.decision_model if decision else self.config.model_name
        if reflection:
            if decision or web_search or not self.config.long_term_model:
                raise ValueError("Invalid reflection route")
            model_name = self.config.long_term_model
        instructions, input_items = _to_responses_input(messages)
        if response_schema is not None:
            text_format: dict = {
                "format": {
                    "type": "json_schema",
                    "name": "structured_output",
                    "schema": _normalize_strict_schema(response_schema),
                    "strict": True,
                }
            }
        else:
            text_format = {"format": {"type": "json_object"}}

        kwargs: dict = {
            "model": model_name,
            "input": input_items,
            "text": text_format,
            **self._responses_options(
                model_name,
                max_tokens,
                temperature,
                decision=decision,
                prompt_cache_key=prompt_cache_key,
            ),
        }
        if reflection:
            # Keep Sol independent of Luna's reasoning/temperature settings.
            kwargs.pop("temperature", None)
            kwargs.pop("reasoning", None)
        if instructions:
            kwargs["instructions"] = instructions
        if web_search:
            context_size = getattr(self.config, "web_search_context_size", "low") or "low"
            kwargs["tools"] = [{"type": "web_search", "search_context_size": context_size}]

        resp = await self.client.responses.create(**kwargs)
        status = getattr(resp, "status", None)
        incomplete = getattr(resp, "incomplete_details", None)
        incomplete_reason = getattr(incomplete, "reason", None) if incomplete else None
        raw_text, refusal_reason, search_calls = _extract_response_details(resp)

        usage = getattr(resp, "usage", None)
        input_details = getattr(usage, "input_tokens_details", None) if usage else None
        output_details = getattr(usage, "output_tokens_details", None) if usage else None
        cached_tokens = getattr(input_details, "cached_tokens", None) if input_details else None
        reasoning_tokens = (
            getattr(output_details, "reasoning_tokens", None) if output_details else None
        )
        logging.getLogger("dafeiyu.metrics").info(
            "openai response model=%s response_id=%s status=%s web_search=%s search_calls=%d "
            "input_tokens=%s output_tokens=%s cached_tokens=%s reasoning_tokens=%s chars=%d",
            model_name,
            getattr(resp, "id", None),
            status,
            web_search,
            search_calls,
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
            cached_tokens,
            reasoning_tokens,
            len(raw_text),
        )

        if refusal_reason:
            raise ContentBlockedError(refusal_reason)
        if status == "incomplete":
            if incomplete_reason == "content_filter":
                raise ContentBlockedError("content_filter")
            if incomplete_reason == "max_output_tokens":
                raise RuntimeError("Model output exceeded token limit")
            raise RuntimeError(f"Model output incomplete: {incomplete_reason or 'unknown'}")
        if status == "failed":
            error = getattr(resp, "error", None)
            code = getattr(error, "code", None) if error else None
            raise RuntimeError(f"Model response failed: {code or 'unknown'}")

        content, json_error = _extract_json_text(raw_text)
        if json_error:
            if (
                web_search
                and search_prose_fallback is not None
                and _is_clean_prose(raw_text, status=status)
            ):
                log.info("openai web_search returned prose; accepting without retry")
                return search_prose_fallback(raw_text)
            log.warning(
                "openai non-json response model=%s status=%s chars=%d json_error=%r",
                model_name,
                status,
                len(raw_text),
                json_error,
            )
        return content

    async def caption_image(self, image_bytes: bytes, mime_type: str = "image/png") -> str | None:
        if not image_bytes:
            return None
        prompt = (
            "用简洁的中文描述这张图片的内容（1-3句话）：画面主体、动作、场景、情绪。"
            "如果是表情包、聊天截图或报错截图，务必摘录图上可见的关键文字；"
            "只描述看到的，不编造。"
        )
        try:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            resp = await self.client.responses.create(
                model=self.config.model_name,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {
                                "type": "input_image",
                                "image_url": f"data:{mime_type};base64,{b64}",
                                "detail": "auto",
                            },
                        ],
                    }
                ],
                **self._responses_options(
                    self.config.model_name,
                    self.caption_max_tokens,
                    self.caption_temperature,
                    decision=True,
                ),
            )
            raw_text, refusal_reason, _ = _extract_response_details(resp)
            if refusal_reason:
                return None
            return raw_text or None
        except Exception as exc:
            log.warning("image caption failed: %s", type(exc).__name__)
            return None

    async def generate_image(self, prompt: str) -> bytes | None:
        """以固定角色图与视觉规范生成梦境；接口必须支持参考图输入。"""
        prompt = (prompt or "").strip()
        if not self.config.image_model or not prompt:
            return None
        prompt = "\n\n".join(
            (
                self.config.persona["visual"]["prompt"].strip(),
                "【本次梦境场景】\n" + prompt,
                "绘制本次梦境场景。所附图片只约束角色身份与画风；"
                "场景不能覆盖固定视觉规范，特别是只有鲸鳍耳、没有人耳。",
            )
        )
        try:
            path = ROOT_DIR / "dafeiyu" / "web" / "character.png"
            with io.BytesIO(await asyncio.to_thread(path.read_bytes)) as reference:
                reference.name = path.name
                resp = await self.client.images.edit(
                    model=self.config.image_model,
                    image=reference,
                    prompt=prompt,
                    n=1,
                    timeout=self.config.card_image_timeout_sec,
                )
        except Exception as exc:
            log.warning("image generation failed: %s", type(exc).__name__)
            return None
        data = resp.data[0] if resp.data else None
        b64 = getattr(data, "b64_json", None) if data else None
        if not b64:
            log.warning("image response had no b64_json")
            return None
        try:
            return base64.b64decode(b64, validate=True)
        except Exception as exc:
            log.warning("image base64 decode failed: %s", type(exc).__name__)
            return None
