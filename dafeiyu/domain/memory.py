from __future__ import annotations

import json
import math
import struct
import time

from dafeiyu.config import AppConfig
from dafeiyu.domain.conversation import prompt_person
from dafeiyu.domain.state import StateDomain

_STALE_RELATIVE_WHEN = frozenset(
    {"", "某时", "刚才", "刚刚", "今天", "昨天", "前天", "前几天", "上次", "最近", "刚才聊天", "聊天记录"}
)


class MemoryDomain:
    def __init__(self, config: AppConfig):
        self.config = config
        self.state_domain = StateDomain(config)

    def vec_pack(self, vec: list[float]) -> bytes:
        if not vec or not all(math.isfinite(value) for value in vec):
            raise ValueError("Cannot store an empty or non-finite vector")
        return struct.pack(f"<{len(vec)}f", *vec)

    def vec_unpack(self, blob: bytes) -> list[float]:
        return list(struct.unpack(f"<{len(blob) // 4}f", blob))

    def cosine(self, a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        denominator = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        return sum(x * y for x, y in zip(a, b, strict=True)) / denominator if denominator else 0.0

    def _card_when(self, card: dict, now: float) -> str:
        raw_when = (card.get("when") or "").strip()
        ts = 0.0
        evidence = card.get("evidence") or []
        if isinstance(evidence, list):
            ev_ts = [float(e.get("ts") or 0.0) for e in evidence if isinstance(e, dict)]
            if ev_ts:
                ts = max(ev_ts)
        if ts <= 0:
            ts = float(card.get("created_at") or 0.0)
        age = self.state_domain.format_relative_age(ts, now) if ts > 0 else ""
        if age and (raw_when in _STALE_RELATIVE_WHEN or raw_when == age):
            return age
        if age and raw_when:
            return f"{age}（{raw_when}）"
        return raw_when or "某时"

    def render_recall_block(
        self, cards: list[dict], people: dict[str, str], *, now: float | None = None
    ) -> str:
        if not cards:
            return ""
        now = time.time() if now is None else now
        sorted_cards = sorted(cards, key=lambda card: (-card.get("score", 0), -card.get("id", 0)))
        lines = []
        for card in sorted_cards:
            kind_str = card.get("kind") or "事实"
            subjects = card.get("subject_ids", [])
            if not subjects and kind_str != "imagination":
                if card.get("origin") == "compression" and kind_str == "reality":
                    kind_str = "reality，群聊共同记忆（未绑定个人档案）"
                else:
                    kind_str = f"{kind_str}，未归属历史线索（非当前个人事实）"
            line = self.config.recall_card_template.format(
                kind=kind_str,
                when=self._card_when(card, now),
                who=card.get("who") or "群里",
                what=(card.get("what") or "").strip(),
                vibe=(card.get("vibe") or "").strip(),
            )
            meta = {
                "subject_ids": [prompt_person(people, oid) for oid in subjects],
                "confidence": card.get("confidence", "uncertain"),
            }
            if subjects and card.get("reporter_ids"):
                meta["reporter_ids"] = [prompt_person(people, oid) for oid in card["reporter_ids"]]
            if excerpt := card.get("excerpt"):
                reporter, quote = excerpt
                meta["原文片段"] = {"发言人": prompt_person(people, reporter), "原文": quote}
            line += " " + json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
            lines.append(line)
        return self.config.recall_header + "\n".join(lines)

    def format_card_for_embed(self, card: dict) -> str:
        parts = []
        for key in ("kind", "when", "who", "what", "vibe", "hooks"):
            value = (card.get(key) or "").strip()
            if value:
                parts.append(value)
        return " | ".join(parts)
