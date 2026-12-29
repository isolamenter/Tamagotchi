"""One participation decision for a numbered, conversation-local snapshot."""

from __future__ import annotations

import math
from dataclasses import dataclass

PROACTIVE_REACTIONS = frozenset({"LAUGH", "THUMBSUP", "HEART", "APPLAUSE", "JIAYI", "SMILE", "OK"})
SCORES = ("continuation", "bot_relevance", "open_topic", "other_directed")
OPTIONS = {
    "addressed_to": ["bot", "group", "other", "unclear"],
    "topic_state": ["ongoing", "resolved", "ended", "switched"],
    "participation": ["silent", "reaction", "brief", "reply"],
}
PROPERTIES = {
    **{key: {"type": "number"} for key in SCORES},
    **{key: {"type": "string", "enum": choices} for key, choices in OPTIONS.items()},
    "target_message_ids": {"type": "array", "items": {"type": "string"}},
    "reason": {"type": "string"},
    "topic": {"type": "string"},
    "reaction": {"type": "string"},
    "proactive_answered": {"type": "boolean"},
}
PARTICIPATION_JSON_SCHEMA = {
    "type": "object",
    "properties": PROPERTIES,
    "required": list(PROPERTIES),
}


def compute_participation_score(data: dict) -> tuple[float, float]:
    for key in SCORES:
        raw = data.get(key)
        if type(raw) not in (int, float) or not math.isfinite(raw) or not 0 <= raw <= 1:
            raise ValueError(f"invalid participation score: {key}")
    continuation = data["continuation"]
    ambient = max(data["bot_relevance"], data["open_topic"]) * (1 - data["other_directed"])
    return max(continuation, ambient), continuation


@dataclass(frozen=True)
class Participation:
    action: str
    targets: list[dict]
    reason: str
    topic: str
    answered: bool
    reaction: str
    continuation: float
    addressed_to: str
    reflection: str = ""
    intentions: tuple[str, ...] = ()

    def fast_match(self, threshold: float, fresh_ids: set[int], window_end: float) -> bool:
        return (
            self.addressed_to == "bot"
            and self.continuation >= threshold
            and any(
                r["id"] in fresh_ids
                and r.get("is_observer")
                and not r.get("mentions")
                and (
                    r.get("parent_role") == "assistant"
                    or (not r.get("parent_role") and r["ts"] <= window_end)
                )
                for r in self.targets
            )
        )


def decide(data: dict, rows: list[dict], fresh_ids: set[int], threshold: float) -> Participation:
    if not isinstance(data, dict) or not PROPERTIES.keys() <= data.keys():
        raise ValueError("missing participation fields")
    score, continuation = compute_participation_score(data)
    if (
        any(data[k] not in values for k, values in OPTIONS.items())
        or type(data["proactive_answered"]) is not bool
        or any(not isinstance(data[k], str) for k in ("reaction", "reason", "topic"))
    ):
        raise ValueError("invalid participation fields")
    labels = data["target_message_ids"]
    available = {f"M{i}": r for i, r in enumerate(reversed(rows), 1) if r["role"] == "user"}
    if (
        not isinstance(labels, list)
        or any(not isinstance(k, str) or k not in available for k in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("invalid target messages")
    targets = [r for k, r in reversed(available.items()) if k in labels]
    action, audience = data["participation"], data["addressed_to"]
    if action != "silent" and not any(r["id"] in fresh_ids for r in targets):
        raise ValueError("no new target")
    if (
        audience == "bot"
        and targets
        and all(
            r.get("parent_role") in ("user", "unknown") or r.get("mentions")
            for r in targets
            if r["id"] in fresh_ids
        )
    ):
        action = "silent"
    if audience in ("other", "unclear") or data["topic_state"] != "ongoing":
        action = "silent"
    if action in ("brief", "reply") and score < threshold:
        action = "silent"
    if action == "reaction" and data["reaction"] not in PROACTIVE_REACTIONS:
        raise ValueError("invalid reaction")
    reason, topic = data["reason"].strip(), data["topic"].strip()
    if action in ("brief", "reply") and (not reason or not topic):
        raise ValueError("missing topic or reason")
    if audience == "bot" and continuation >= 0.5:
        reason = "群友正在延续与你的对话，请直接接续回答：" + reason
    return Participation(
        action,
        targets,
        reason,
        topic,
        data["proactive_answered"],
        data["reaction"],
        continuation,
        audience,
    )


def allowed_echo(text: str, rows: list[dict]) -> bool:
    """Only permit exact echoes of harmless group chants, once per recent run."""
    matches = [r for r in rows if r["content"].strip() == text]
    if not any(r["role"] == "user" for r in matches):
        return True
    if text not in {
        "禁止加班",
        "老板大气",
        "下班",
        "下班！",
        "好耶",
        "好耶！",
        "确实",
        "+1",
        "笑死",
        "恭喜",
        "恭喜！",
        "生日快乐",
    }:
        return False
    return (
        not any(r["role"] == "assistant" for r in matches)
        and len(
            {
                r["sender_open_id"]
                for r in matches
                if r.get("sender_open_id") and r.get("content_kind", "text") == "text"
            }
        )
        >= 2
    )
