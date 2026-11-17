from __future__ import annotations

import json
from dataclasses import dataclass

REPLY_MODES = frozenset({"reaction", "normal", "substantive"})


def reply_json_schema(*, include_image_prompt: bool = False) -> dict:
    """Return the JSON Schema enforced on non-search Gemini reply calls."""
    properties: dict = {
        "reply_mode": {"type": "string", "enum": sorted(REPLY_MODES)},
        "reply": {"type": "string"},
        "meme_tag": {"type": "string"},
        "meme_evidence": {"type": "string"},
    }
    required = ["reply_mode", "reply", "meme_tag", "meme_evidence"]
    if include_image_prompt:
        properties["image_prompt"] = {"type": "string"}
        required = ["reply_mode", "reply"]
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
    meme_tag: str = ""
    image_prompt: str = ""
    example_ids: frozenset[str] = frozenset()
    meme_evidence: str = ""

    @classmethod
    def wrap_plain_text(cls, text: str) -> str:
        """Wrap clean search prose into a normal-mode JSON reply payload."""
        return json.dumps(
            {
                "reply_mode": "normal",
                "reply": text.strip(),
                "meme_tag": "",
                "meme_evidence": "",
            },
            ensure_ascii=False,
        )

    @classmethod
    def parse(cls, content: str) -> GeneratedReply:
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("Expected a reply object")
        text, mode = data.get("reply"), data.get("reply_mode")
        if not isinstance(text, str) or not text.strip() or mode not in REPLY_MODES:
            raise ValueError("Invalid reply contract")
        tag = data.get("meme_tag", "")
        evidence = data.get("meme_evidence", "")
        return cls(
            text.strip(),
            mode,
            str(data.get("speaker_name") or "").strip(),
            tag.strip() if isinstance(tag, str) else "",
            str(data.get("image_prompt") or "").strip(),
            meme_evidence=evidence.strip() if isinstance(evidence, str) else "",
        )
