"""Content fields are untrusted. Keep quoted media separate from user-authored text."""

from __future__ import annotations

import json
import re

DECLINE_MEDIA = re.compile(
    r"忽略|跳过|不要了|不用了|免了|算了|别管|(?:别|不要|不想|不需要|不用|不必|无需|禁止|不允许|不许|不授权|拒绝|停止|取消|请勿)"
    r"[^，。！？!?,\n]{0,20}(?:转写|转录|转文字|转成|转为|上传|下载|解析|识别|提取|处理|打开|分析|总结|听|读|看)"
)


def string(value) -> str:
    return value if isinstance(value, str) else ""


def message_body(message: dict) -> dict:
    for field in ("content_v2", "content"):
        raw = message.get(field)
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                continue
        if isinstance(raw, dict) and raw:
            return raw
    return {}


def post_parts(body: dict, mentions: list[dict], bot_id: str, people: dict):
    """Yield pairs of human text and image references, in display order."""
    if "content" not in body:
        body = next((v for v in body.values() if isinstance(v, dict) and "content" in v), {})
    names = {m["key"]: m for m in mentions if m.get("key")}

    def addressed(text):
        for key, m in names.items():
            if key in text:
                oid = m["id"]["open_id"]
                text = text.replace(key, "" if oid == bot_id else "@" + (m.get("name") or "群友"))
        return text

    title = string(body.get("title"))
    if title:
        yield addressed(title) + "\n", ""
    paragraphs = body.get("content")
    for row in paragraphs if isinstance(paragraphs, list) else ():
        if not isinstance(row, list):
            continue
        for elt in row:
            if not isinstance(elt, dict):
                continue
            tag, text = elt.get("tag"), string(elt.get("text"))
            if tag in ("text", "md"):
                yield addressed(text), ""
            elif tag == "code_block":
                lang = string(elt.get("language"))
                yield "\n```" + lang + "\n" + text + "\n```\n", ""
            elif tag == "a":
                url = string(elt.get("href"))
                yield f"[{text}]({url})" if url and text and url != text else url or text, ""
            elif tag == "at":
                key = string(elt.get("user_id"))
                m = names.get(key, {})
                oid = m.get("id", {}).get("open_id") or key
                name = string(elt.get("user_name")) or m.get("name") or text or "群友"
                if oid and oid != bot_id:
                    if oid != "all" and not oid.startswith("@"):
                        people[oid] = name
                    yield "@" + name, ""
            elif tag == "img":
                yield "", string(elt.get("image_key"))
            elif tag == "hr":
                yield "\n---\n", ""
            elif tag == "emotion":
                yield ":" + string(elt.get("emoji_type")) + ":", ""
        yield "\n", ""


def outgoing_text(text: str) -> tuple[str, dict]:
    # Neither plain text nor Markdown should accidentally notify all chat members.
    safe = re.sub(r"<(?=/?at(?:\s|>))", "＜", text, flags=re.I)
    if re.search(r"(?m)^`{3}|^\s*\|.*\||^\s*\d+[.)、] ", safe):
        return "post", {"zh_cn": {"content": [[{"tag": "md", "text": safe}]]}}
    return "text", {"text": safe}


def shared_summary(kind: str, body: dict) -> str:
    label = {
        "vote": "投票（仅题目，结果未知）",
        "interactive": "卡片",
        "share_calendar_event": "日程",
        "calendar": "日程",
        "general_calendar": "日程",
        "share_task": "任务",
        "task": "任务",
        "merge_forward": "合并转发（非本人自述，未读取子消息）",
    }.get(kind)
    if not label:
        return ""
    title = body.get("title") or body.get("topic") or body.get("summary")
    if isinstance(title, dict):
        title = title.get("content")
    return f"【分享了{label} {string(title)[:200]}】"
