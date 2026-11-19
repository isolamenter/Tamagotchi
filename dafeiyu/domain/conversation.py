from __future__ import annotations

import re

from dafeiyu.config import AppConfig
from dafeiyu.domain.style import StyleDomain

HISTORY_MAX_MESSAGES = 40
HISTORY_MAX_CHARS = 8000
HISTORY_MESSAGE_MAX_CHARS = 1000
RECENT_DIRECT_MESSAGES = 8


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

    def render_style_examples(self, query: str, *, scope: str = "reply") -> str:
        return self.style_domain.render_examples_block(query, scope=scope)

    def wrap_user(
        self,
        text: str,
        sender_name: str = "",
        is_observer: bool = False,
        *,
        people: dict[str, str],
        sender_open_id: str = "",
        mentions=(),
    ) -> str:
        speaker = spoken_name(sender_name, sender_open_id)
        speaker = f"群友 {speaker}" if speaker else "群友（名字未知）"
        sender = f"【{prompt_person(people, sender_open_id)}】" if sender_open_id else ""
        targets = []
        for mention in mentions:
            if open_id := mention.get("open_id"):
                person = prompt_person(people, open_id)
                name = spoken_name(mention.get("name", ""), open_id)
                targets.append(f"{name}({person})" if name else person)
        if targets:
            text = f"【提及 {'、'.join(dict.fromkeys(targets))}】{text}"
        text = sender + text
        if is_observer:
            return self.config.user_wrap_observer_template.format(speaker=speaker, user_text=text)
        if sender_name or sender_open_id or targets:
            return self.config.user_wrap_direct_template.format(speaker=speaker, user_text=text)
        return self.config.user_wrap_template.format(user_text=text)

    def base_messages(
        self, system_content: str, history: list[dict], people: dict[str, str]
    ) -> list[dict]:
        newest_first = range(len(history) - 1, -1, -1)
        direct = [
            i
            for i in newest_first
            if history[i].get("source", "direct") == "direct" and not history[i].get("is_observer")
        ][:RECENT_DIRECT_MESSAGES]
        priority = direct + [i for i in newest_first if i not in direct]
        selected = {}
        remaining = HISTORY_MAX_CHARS
        for i in priority:
            item = history[i]
            text = item["content"]
            if len(text) > HISTORY_MESSAGE_MAX_CHARS:
                text = text[:HISTORY_MESSAGE_MAX_CHARS] + "…（历史消息已截短）"
            if item["role"] == "user":
                text = self.wrap_user(
                    text,
                    sender_name=item.get("sender_name", ""),
                    is_observer=item.get("is_observer", False),
                    people=people,
                    sender_open_id=item.get("sender_open_id", ""),
                    mentions=item.get("mentions", ()),
                )
            elif item.get("source") == "dream":
                text = "【梦境想象】" + text
            if len(text) <= remaining:
                selected[i] = {"role": item["role"], "content": text}
                remaining -= len(text)
            if len(selected) == HISTORY_MAX_MESSAGES or not remaining:
                break
        messages = [{"role": "system", "content": system_content}]
        messages.extend(selected[i] for i in sorted(selected))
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
