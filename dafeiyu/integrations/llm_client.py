from __future__ import annotations

import base64
import json
import logging
import math
from collections.abc import Callable

from openai import AsyncOpenAI

from dafeiyu.config import ROOT_DIR, AppConfig

log = logging.getLogger("dafeiyu")
NON_JSON_PREVIEW_CHARS = 200
_JSON_REPLY_MARKERS = ('"reply_mode"', '"reply"', '"meme_tag"', '"meme_evidence"')
_BLOCKED_FINISH_REASONS = frozenset(
    {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "SPII", "BLOCKLIST", "IMAGE_SAFETY"}
)


class ContentBlockedError(RuntimeError):
    """Raised when Gemini blocks generation via prompt_feedback or finish_reason."""

    def __init__(self, block_reason: str):
        super().__init__(block_reason)
        self.block_reason = block_reason


def _summarize_gemini_candidates(candidates: list) -> tuple[list[str], int, int, list[str]]:
    """提取 Gemini 候选响应的结构元数据（part 类型、搜索 grounding 计数、finish_message）。"""
    part_kinds: list[str] = []
    search_queries = 0
    grounding_chunks = 0
    finish_messages: list[str] = []
    for candidate in candidates:
        finish_message = getattr(candidate, "finish_message", None)
        if finish_message:
            finish_messages.append(str(finish_message)[:NON_JSON_PREVIEW_CHARS])
        grounding = getattr(candidate, "grounding_metadata", None)
        if grounding:
            search_queries += len(getattr(grounding, "web_search_queries", None) or ())
            grounding_chunks += len(getattr(grounding, "grounding_chunks", None) or ())
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or ():
            if getattr(part, "thought", False):
                part_kinds.append("thought")
            elif getattr(part, "function_call", None) is not None:
                part_kinds.append("function_call")
            elif getattr(part, "tool_call", None) is not None:
                part_kinds.append("tool_call")
            elif getattr(part, "executable_code", None) is not None:
                part_kinds.append("executable_code")
            elif getattr(part, "inline_data", None) is not None:
                part_kinds.append("inline_data")
            elif getattr(part, "text", None) is not None:
                part_kinds.append("text")
            else:
                part_kinds.append("other")
    return part_kinds, search_queries, grounding_chunks, finish_messages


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


def _is_clean_prose(raw_text: str, finish_reasons: list, block_reason: object) -> bool:
    """Return True only when raw_text is complete natural-language prose without JSON fragments."""
    stripped = (raw_text or "").strip()
    if (
        not stripped
        or block_reason
        or not finish_reasons
        or any(reason != "STOP" for reason in finish_reasons)
    ):
        return False
    if stripped.startswith(("{", "[", "```")):
        return False
    return not any(marker in stripped for marker in _JSON_REPLY_MARKERS)


def _strip_system_snippet(messages: list[dict], snippet: str) -> list[dict]:
    if not snippet:
        return messages
    cleaned = []
    for msg in messages:
        content = msg.get("content") or ""
        if msg.get("role") == "system" and snippet in content:
            updated = content.replace("\n" + snippet, "").replace(snippet, "").strip()
            if updated:
                cleaned.append({**msg, "content": updated})
        else:
            cleaned.append(msg)
    return cleaned


def _to_gemini_contents(messages: list[dict]) -> tuple[str, list[dict]]:
    """把 OpenAI 风格 [{role, content}] 转成 Gemini 的 (system_instruction, contents)。

    - 所有普通 role=system 的消息拼成一段 system_instruction（按出现顺序换行连接）。
    - 带 _gemini_inline=True 的尾随提示保留在当前位置（作为 user 语境块），避免被前置稀释。
    - role=user → Gemini role "user"，role=assistant → "model"。
    - contents 用 dict 结构（genai SDK 直接接受），保证本函数不依赖 google-genai。
    """
    system_parts: list[str] = []
    contents: list[dict] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        if role == "system":
            if content:
                if msg.get("_gemini_inline"):
                    contents.append({"role": "user", "parts": [{"text": content}]})
                else:
                    system_parts.append(content)
            continue
        gem_role = "model" if role == "assistant" else "user"
        contents.append({"role": gem_role, "parts": [{"text": content}]})
    return "\n".join(system_parts), contents


class LLMClient:
    """统一的 LLM 门面：按 config.llm_provider 在 OpenAI 兼容路径与 Gemini 原生 SDK 之间分流。

    对话、记忆向量、读图与生图能力对调用方暴露相同签名，
    切换 provider 不需要改任何 service。
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.provider = config.llm_provider
        if self.provider == "gemini":
            # 惰性 import：未装 google-genai 时本模块仍可导入（纯函数 helper 可单测）
            from google import genai
            from google.genai import types

            self._types = types
            http_options = (
                types.HttpOptions(base_url=config.gemini_base_url)
                if config.gemini_base_url
                else None
            )
            self._genai = genai.Client(
                api_key=config.gemini_api_key,
                http_options=http_options,
            )
            self.client = None
        else:
            self._genai = None
            self._types = None
            self.client = AsyncOpenAI(
                base_url=config.openai_base_url,
                api_key=config.openai_api_key,
            )

    async def close(self) -> None:
        if self.provider == "gemini":
            await self._genai.aio.aclose()
            self._genai.close()
        else:
            await self.client.close()

    async def embed_texts(self, texts: list[str], *, purpose: str = "") -> list[list[float]] | None:
        normalized = [(text or "").strip() for text in texts]
        if not normalized:
            return []
        if any(not text for text in normalized):
            return None
        try:
            if self.provider == "gemini":
                config = None
                contents = normalized
                if self.config.embed_model.rstrip("/").endswith("gemini-embedding-001"):
                    task_types = {
                        "retrieval_document": "RETRIEVAL_DOCUMENT",
                        "retrieval_query": "RETRIEVAL_QUERY",
                    }
                    task_type = task_types.get(purpose)
                    if task_type:
                        config = self._types.EmbedContentConfig(task_type=task_type)
                elif self.config.embed_model.rstrip("/").endswith("gemini-embedding-2"):
                    if purpose == "retrieval_query":
                        normalized = [f"task: search result | query: {text}" for text in normalized]
                    elif purpose == "retrieval_document":
                        normalized = [f"title: none | text: {text}" for text in normalized]
                    contents = [
                        self._types.Content(parts=[self._types.Part(text=text)])
                        for text in normalized
                    ]
                resp = await self._genai.aio.models.embed_content(
                    model=self.config.embed_model,
                    contents=contents,
                    config=config,
                )
                vectors = [list(item.values) for item in (resp.embeddings or [])]
            else:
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

    def _openai_completion_options(self, model_name: str, max_tokens: int, temperature: float) -> dict:
        if model_name == "gpt-6-luna":
            # Luna uses the default temperature when reasoning is enabled.
            return {"max_completion_tokens": max_tokens, "reasoning_effort": "low"}
        return {"max_tokens": max_tokens, "temperature": temperature}

    async def chat_json(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float,
        decision: bool = False,
        web_search: bool = False,
        response_schema: dict | None = None,
        search_prose_fallback: Callable[[str], str] | None = None,
    ) -> str:
        if web_search and self.provider != "gemini":
            raise ValueError("Web search requires the Gemini provider")
        model_name = self.config.decision_model if decision else self.config.model_name
        if self.provider == "gemini":
            content, clean_prose = await self._gemini_chat(
                messages,
                model_name=model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=True,
                web_search=web_search,
                response_schema=None if web_search else response_schema,
            )
            if web_search and not _is_json_object(content):
                if clean_prose and search_prose_fallback is not None:
                    log.info("gemini web_search returned prose; accepting without retry")
                    return search_prose_fallback(content)
                log.warning(
                    "gemini web_search produced non-json output; retrying without web_search"
                )
                content, _ = await self._gemini_chat(
                    _strip_system_snippet(
                        messages, getattr(self.config, "web_search_prompt", "")
                    ),
                    model_name=model_name,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=True,
                    web_search=False,
                    response_schema=response_schema,
                )
            return content
        openai_messages = [
            {k: v for k, v in msg.items() if not k.startswith("_")} for msg in messages
        ]
        resp = await self.client.chat.completions.create(
            model=model_name,
            messages=openai_messages,
            response_format={"type": "json_object"},
            **self._openai_completion_options(model_name, max_tokens, temperature),
        )
        if resp.choices[0].finish_reason == "length":
            raise RuntimeError("Model output exceeded token limit")
        raw_text = (resp.choices[0].message.content or "").strip()
        content, json_error = _extract_json_text(raw_text)
        if json_error:
            log.warning(
                "openai non-json response model=%s finish_reason=%s chars=%d "
                "json_error=%r preview=%r",
                model_name,
                resp.choices[0].finish_reason,
                len(raw_text),
                json_error,
                raw_text[:NON_JSON_PREVIEW_CHARS],
            )
        return content

    async def _gemini_chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float,
        model_name: str,
        json_mode: bool,
        web_search: bool = False,
        response_schema: dict | None = None,
    ) -> tuple[str, bool]:
        system_instruction, contents = _to_gemini_contents(messages)
        config_kwargs = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"
            if response_schema is not None and not web_search:
                config_kwargs["response_json_schema"] = response_schema
        if web_search:
            config_kwargs["tools"] = [self._types.Tool(google_search=self._types.GoogleSearch())]
        try:
            resp = await self._genai.aio.models.generate_content(
                model=model_name,
                contents=contents,
                config=self._types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            message = getattr(exc, "message", "") or ""
            if self.config.gemini_api_key:
                message = message.replace(self.config.gemini_api_key, "[REDACTED]")
            log.warning(
                "gemini request failed model=%s error=%s code=%s status=%s message=%r",
                model_name,
                type(exc).__name__,
                getattr(exc, "code", None),
                getattr(exc, "status", None),
                message,
            )
            raise
        raw_text = (resp.text or "").strip()
        content = raw_text
        json_error = ""
        if json_mode:
            content, json_error = _extract_json_text(raw_text)
        candidates = resp.candidates or []
        finish_reasons = [candidate.finish_reason for candidate in candidates]
        part_kinds, search_queries, grounding_chunks, finish_messages = (
            _summarize_gemini_candidates(candidates)
        )
        usage = resp.usage_metadata
        block_reason = resp.prompt_feedback.block_reason if resp.prompt_feedback else None
        blocked_finish = next(
            (reason for reason in finish_reasons if reason in _BLOCKED_FINISH_REASONS), None
        )
        effective_block = block_reason or (blocked_finish if not content else None)
        abnormal = (
            not content
            or bool(json_error)
            or bool(effective_block)
            or any(reason != "STOP" for reason in finish_reasons)
        )
        preview = raw_text[:NON_JSON_PREVIEW_CHARS] if json_error and raw_text else ""
        log.log(
            logging.WARNING if abnormal else logging.INFO,
            "gemini response model=%s response_id=%s web_search=%s finish_reasons=%s "
            "finish_messages=%s block_reason=%s part_kinds=%s search_queries=%d "
            "grounding_chunks=%d max_output_tokens=%d prompt_tokens=%s output_tokens=%s "
            "thought_tokens=%s total_tokens=%s chars=%d json_error=%r preview=%r",
            model_name,
            resp.response_id,
            web_search,
            finish_reasons,
            finish_messages,
            block_reason,
            part_kinds,
            search_queries,
            grounding_chunks,
            max_tokens,
            usage.prompt_token_count if usage else None,
            usage.candidates_token_count if usage else None,
            usage.thoughts_token_count if usage else None,
            usage.total_token_count if usage else None,
            len(content),
            json_error,
            preview,
        )
        if effective_block:
            raise ContentBlockedError(str(effective_block))
        return content, _is_clean_prose(raw_text, finish_reasons, effective_block)

    # 图片描述（读图）上限：兼顾表情包文字、美食/画面氛围与报错截图关键信息。
    caption_max_tokens = 250
    caption_temperature = 0.3

    async def describe_image(
        self, image_bytes: bytes, *, mime_type: str = "image/jpeg"
    ) -> str | None:
        """看图并用简洁中文描述内容（≤150字，保留图上关键文字）。

        复用 CHAT_MODEL（两边后端的主力 chat 模型都有 vision），失败安静返回 None。
        字节只在内存里过一遍，不落盘。
        """
        if not image_bytes:
            return None
        if image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            mime_type = "image/png"
        elif image_bytes[:6] in (b"GIF87a", b"GIF89a"):
            mime_type = "image/gif"
        prompt = (
            "用简洁中文描述这张图片（≤150字）：先说画面主体和气氛；"
            "如果是表情包、聊天截图或报错截图，务必摘录图上可见的关键文字；"
            "只描述看到的，不编造。"
        )
        try:
            if self.provider == "gemini":
                assert self._genai is not None
                assert self._types is not None
                resp = await self._genai.aio.models.generate_content(
                    model=self.config.model_name,
                    contents=[
                        self._types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        prompt,
                    ],
                    config=self._types.GenerateContentConfig(
                        temperature=self.caption_temperature,
                        max_output_tokens=self.caption_max_tokens,
                    ),
                )
                return (resp.text or "").strip() or None
            assert self.client is not None
            b64 = base64.b64encode(image_bytes).decode("ascii")
            resp = await self.client.chat.completions.create(
                model=self.config.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                            },
                        ],
                    }
                ],
                **self._openai_completion_options(
                    self.config.model_name, self.caption_max_tokens, self.caption_temperature
                ),
            )
            return (resp.choices[0].message.content or "").strip() or None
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
        if self.provider == "gemini":
            return await self._gemini_image(prompt)
        assert self.client is not None
        try:
            with (ROOT_DIR / "dafeiyu" / "web" / "character.png").open("rb") as reference:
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

    async def _gemini_image(self, prompt: str) -> bytes | None:
        try:
            assert self._genai is not None
            assert self._types is not None
            resp = await self._genai.aio.models.generate_content(
                model=self.config.image_model,
                contents=[
                    self._types.Part.from_bytes(
                        data=(ROOT_DIR / "dafeiyu" / "web" / "character.png").read_bytes(),
                        mime_type="image/png",
                    ),
                    prompt,
                ],
                config=self._types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                ),
            )
        except Exception as exc:
            log.warning("gemini image generation failed: %s", type(exc).__name__)
            return None
        candidates = getattr(resp, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    return inline.data
        log.warning("gemini image response had no inline image data")
        return None
