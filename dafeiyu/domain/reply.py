from __future__ import annotations

import json
from dataclasses import dataclass

REPLY_MODES = frozenset({"reaction", "normal", "substantive"})


def reply_json_schema(
    *, include_image_prompt: bool = False, intentions: tuple[str, ...] = ()
) -> dict:
    """Return the JSON Schema enforced on reply calls."""
    properties: dict = {
        "reply_mode": {"type": "string", "enum": sorted(REPLY_MODES)},
        "reply": {"type": "string"},
    }
    required = ["reply_mode", "reply"]
    if intentions:
        properties["used_intentions"] = {
            "type": "array",
            "items": {"type": "string", "enum": list(intentions)},
        }
        required.append("used_intentions")
    if include_image_prompt:
        properties["image_prompt"] = {"type": "string"}
        required.append("image_prompt")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


@dataclass(frozen=True)
class GeneratedReply:
    text: str
    mode: str
    speaker_name: str = ""
    image_prompt: str = ""
    example_ids: frozenset[str] = frozenset()
    proactive_answered: bool = False
    used_intentions: tuple[str, ...] = ()
    reflection_version: int | None = None

    @classmethod
    def wrap_plain_text(cls, text: str) -> str:
        """Wrap clean search prose into a normal-mode JSON reply payload."""
        return json.dumps(
            {
                "reply_mode": "normal",
                "reply": text.strip(),
            },
            ensure_ascii=False,
        )

    @classmethod
    def parse(cls, content: str, intentions: tuple[str, ...] = ()) -> GeneratedReply:
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("Expected a reply object")
        text, mode = data.get("reply"), data.get("reply_mode")
        if not isinstance(text, str) or not text.strip() or mode not in REPLY_MODES:
            raise ValueError("Invalid reply contract")
        return cls(
            text.strip(),
            mode,
            str(data.get("speaker_name") or "").strip(),
            str(data.get("image_prompt") or "").strip(),
            used_intentions=tuple(
                i
                for i in intentions
                if isinstance(data.get("used_intentions"), list) and i in data["used_intentions"]
            ),
        )


INTENT_GUIDANCE = {
    "casual": "自然闲聊",
    "humor": "接梗、玩笑，但不强行搞笑",
    "emotional_support": "先共情安慰，不主动给建议",
    "knowledge": "准确解答知识问题",
    "problem_solving": "分析问题并提供所需解决方案",
    "memory_recall": "依据已检索的记忆回答，不凭空补全",
    "boundary": "尊重对方明确表达的边界",
}


@dataclass(frozen=True)
class ConversationDecision:
    subject_ids: set[str]
    notice: str = ""
    intent: str = ""
    reply_mode: str = ""
    memory_query: str = ""
    proactive_answered: bool = False
    need_memory: bool = True
    need_web_search: bool = True
    reflection: str = ""
    intentions: tuple[str, ...] = ()
    reflection_version: int | None = None
    changes: tuple[dict, ...] = ()
    need_evidence: bool = False

    def guidance(self) -> str:
        if not self.intent:
            return ""
        return (
            f"\n【对话决策建议：{INTENT_GUIDANCE[self.intent]}；"
            + f"建议回复模式 {self.reply_mode}。以用户真实要求为准，风格例句不合本轮意图时忽略，勿展示内部决策。】"
        )
