from __future__ import annotations

import re
import time

from dafeiyu.config import AppConfig
from dafeiyu.domain.reply import ConversationDecision
from dafeiyu.domain.state import StateDomain
from dafeiyu.domain.style import StyleDomain

HISTORY_MAX_MESSAGES = 40
HISTORY_MAX_CHARS = 8000
HISTORY_MESSAGE_MAX_CHARS = 1000
RECENT_DIRECT_MESSAGES = 8
HISTORY_GAP_SEC = 1800


def prompt_person(people: dict[str, str], open_id: str) -> str:
    return people.setdefault(open_id, f"P{len(people) + 1}")


def spoken_name(sender_name: str, sender_open_id: str = "") -> str:
    """A name the model may address; stored rows from before display-name lookup hold a
    generated "群友-<open_id 后四位>" placeholder, which is not a name."""
    if sender_open_id and sender_name == f"群友-{sender_open_id[-4:]}":
        return ""
    return sender_name


class ConversationContext:
    def __init__(self, config: AppConfig):
        self.config = config
        self.style_domain = StyleDomain(config)
        self.state_domain = StateDomain(config)

    def render_style_examples(self, query: str, *, scope: str = "reply") -> str:
        return self.style_domain.render_examples_block(query, scope=scope)

    def long_reply_example(self, decision: ConversationDecision) -> str:
        if decision.reply_mode != "substantive":
            return ""
        examples = self.config.style_corpus["long_reply"]
        example = examples.get(decision.intent)
        return f"{examples['header']}\n{example.strip()}" if example else ""

    @staticmethod
    def mood_notice(history: list[dict]) -> str:
        last = next((row for row in reversed(history) if row["role"] == "assistant"), None)
        if not last:
            return ""
        age = time.time() - float(last.get("ts") or 0)
        if 0 <= age < 300:
            return "若同一人还在聊同一件事，自然延续刚才的情绪；换人或换话题就重新判断。"
        if 300 <= age < HISTORY_GAP_SEC:
            return "刚才的情绪已淡下来，以眼前语气为主，不延续旧玩笑或委屈。"
        return "不要沿用上次聊天的情绪，按当前情境回应。"

    def current_time_notice(
        self,
        now: float | None = None,
        *,
        last_message_ts: float = 0.0,
    ) -> str:
        now = time.time() if now is None else now
        clock = self.state_domain.format_local_clock(now)
        gap = ""
        if last_message_ts > 0 and now - last_message_ts >= HISTORY_GAP_SEC:
            gap_text = self.state_domain.format_time_gap(now - last_message_ts)
            if gap_text:
                gap = f"（上一条消息在{gap_text}）"
        return f"【当前现场】{clock}{gap}；当前是群聊。"

    def _history_time_prefix(self, prev_ts: float, curr_ts: float, *, skipped: bool) -> str:
        if not curr_ts or curr_ts <= 0:
            return ""
        if not prev_ts or prev_ts <= 0:
            return ""
        delta = curr_ts - prev_ts
        if delta < HISTORY_GAP_SEC and not skipped:
            return ""
        local = self.state_domain.local_time(curr_ts)
        stamp = time.strftime("%m-%d %H:%M", local)
        if skipped and delta >= HISTORY_GAP_SEC:
            return f"【时间：{stamp}，中间省略了更早的群聊】"
        if skipped:
            return f"【时间：{stamp}，中间省略了部分消息】"
        return f"【时间：{stamp}】"

    def wrap_user(
        self,
        text: str,
        sender_name: str = "",
        is_observer: bool = False,
        *,
        people: dict[str, str],
        sender_open_id: str = "",
        mentions=(),
        quoted_context: str = "",
        time_prefix: str = "",
        numbers_only: bool = False,
    ) -> str:
        speaker = spoken_name(sender_name, sender_open_id)
        sender = f"【{prompt_person(people, sender_open_id)}】" if sender_open_id else ""
        targets = []
        for mention in mentions:
            if open_id := mention.get("open_id"):
                person = prompt_person(people, open_id)
                name = spoken_name(mention.get("name", ""), open_id)
                targets.append(f"{name}({person})" if name and not numbers_only else person)
        if targets:
            text = f"【提及 {'、'.join(dict.fromkeys(targets))}】{text}"
        if quoted_context:
            text = f"{quoted_context}\n{text}"
        text = time_prefix + sender + text
        speaker_label = f"群友 {speaker}" if speaker else "群友（名字未知）"
        if numbers_only:
            speaker_label = "群友"
        if is_observer:
            return self.config.user_wrap_observer_template.format(
                speaker=speaker_label, user_text=text
            )
        if sender_name or sender_open_id or targets:
            return self.config.user_wrap_direct_template.format(
                speaker=speaker_label, user_text=text
            )
        return self.config.user_wrap_template.format(user_text=text)

    def base_messages(
        self,
        system_content: str,
        history: list[dict],
        people: dict[str, str],
        *,
        numbers_only: bool = False,
    ) -> list[dict]:
        newest_first = range(len(history) - 1, -1, -1)
        direct = [
            i
            for i in newest_first
            if history[i].get("source", "direct") == "direct" and not history[i].get("is_observer")
        ][:RECENT_DIRECT_MESSAGES]
        priority = direct + [i for i in newest_first if i not in direct]
        selected_indices: list[int] = []
        remaining = HISTORY_MAX_CHARS

        def render(i: int, labels: dict[str, str]) -> tuple[str, str]:
            item = history[i]
            text = item["content"]
            if len(text) > HISTORY_MESSAGE_MAX_CHARS:
                text = text[:HISTORY_MESSAGE_MAX_CHARS] + "…（历史消息已截短）"
            if item["role"] == "user":
                text = self.wrap_user(
                    text,
                    sender_name=item.get("sender_name", ""),
                    is_observer=item.get("is_observer", False),
                    people=labels,
                    sender_open_id=item.get("sender_open_id", ""),
                    mentions=item.get("mentions", ()),
                    numbers_only=numbers_only,
                )
            elif item.get("source") == "dream":
                text = "【梦境想象】" + text
            elif item.get("source") == "diary":
                text = "【当日日记】" + text
            return item["role"], text

        # Reserve space in priority order without assigning permanent speaker IDs.
        estimates = people.copy()
        for i in priority:
            _, text = render(i, estimates)
            if len(text) <= remaining:
                selected_indices.append(i)
                remaining -= len(text)
            if len(selected_indices) == HISTORY_MAX_MESSAGES or not remaining:
                break

        # Reordering P9/P10 can change lengths. Drop the lowest priority item if needed.
        while True:
            labels = people.copy()
            pre_formatted = {i: render(i, labels) for i in sorted(selected_indices)}
            remaining = HISTORY_MAX_CHARS - sum(len(text) for _, text in pre_formatted.values())
            if remaining >= 0:
                people.update(labels)
                break
            selected_indices.pop()
        messages = [{"role": "system", "content": system_content}]
        prev_idx: int | None = None
        prev_ts = 0.0
        for i, (role, text) in pre_formatted.items():
            curr_ts = float(history[i].get("ts") or 0.0)
            skipped = prev_idx is not None and i - prev_idx > 1
            time_prefix = self._history_time_prefix(prev_ts, curr_ts, skipped=skipped)
            if time_prefix and role == "user":
                time_prefix += "\n"
            if time_prefix and len(time_prefix) <= remaining:
                text = time_prefix + text
                remaining -= len(time_prefix)
            messages.append({"role": role, "content": text})
            prev_idx = i
            if curr_ts > 0:
                prev_ts = curr_ts
        return messages

    def clean_text(self, raw: str, mentions: list[dict], bot_open_id: str = "") -> str:
        for mention in mentions or []:
            if not isinstance(mention, dict):
                continue
            key = mention.get("key") or ""
            name = (mention.get("name") or "").strip()
            is_bot = bool(bot_open_id) and (mention.get("id") or {}).get("open_id") == bot_open_id
            if key and key in raw and (is_bot or name):
                raw = raw.replace(key, "" if is_bot else f"@{name} ")
            elif is_bot and name:
                raw = raw.replace(f"@{name}", "")
        return re.sub(r"[ \t]+", " ", raw).strip()
