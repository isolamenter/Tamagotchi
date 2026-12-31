from __future__ import annotations

import json
from collections import deque
from dataclasses import replace
from unittest.mock import patch

from dafeiyu.app import build_container
from dafeiyu.config import load_config
from dafeiyu.integrations.feishu_client import DeliveryRejected


def evidence(mid, quote, relation="self"):
    return {"message_id": mid, "quote": quote, "relation": relation}


def alias(subject, name, mid, quote, relation="self", status="confirmed"):
    return {
        "subject_id": subject,
        "alias": name,
        "status": status,
        "evidence": [evidence(mid, quote, relation)],
    }


def fact(subject, mid, quote, what, *, key="", supersedes=(), relation="self"):
    return {
        "kind": "reality",
        "subject_ids": [subject],
        "who": "小林",
        "what": what,
        "evidence": [evidence(mid, quote, relation)],
        "profile_key": key,
        "profile_category": "preference" if key else "",
        "confidence": "confirmed",
        "supersedes": list(supersedes),
    }


def make_config(db_path: str = "unused-fixture.db", **overrides):
    return load_config(
        {
            "FEISHU_APP_ID": "fixture",
            "FEISHU_APP_SECRET": "fixture",
            "CHAT_MODEL": "fixture-chat",
            "DECISION_MODEL": "fixture-decision",
            "EMBED_MODEL": "fixture-embedding",
            "FEISHU_VERIFICATION_TOKEN": "verify-fixture",
            "GM_TOKEN": "admin-fixture",
            "OPENAI_BASE_URL": "https://example.invalid/v1",
            "OPENAI_API_KEY": "fixture",
            "STATE_DB": db_path,
            **overrides,
        }
    )


def dialogue_decision(
    subjects=(),
    *,
    ambiguous=False,
    intent="casual",
    mode="normal",
    query="",
    answered=False,
    need_memory=True,
    need_web_search=False,
    changes=(),
    need_evidence=False,
):
    return json.dumps(
        dict(
            changes=list(changes),
            need_evidence=need_evidence,
            subject_ids=list(subjects),
            ambiguous=ambiguous,
            intent=intent,
            reply_mode=mode,
            need_memory=need_memory,
            memory_query=query,
            need_web_search=need_web_search,
            proactive_answered=answered,
        ),
        ensure_ascii=False,
    )


def participation_eval(
    *,
    continuation=0.0,
    bot_relevance=0.0,
    open_topic=0.0,
    other_directed=0.0,
    targets=("M1",),
    audience=None,
    action=None,
    topic_state="ongoing",
    reason="",
    topic="",
    reaction="",
    answered=False,
):
    return json.dumps(
        dict(
            target_message_ids=list(targets),
            addressed_to=audience or ("bot" if continuation else "group"),
            participation=action or ("reaction" if reaction else "reply"),
            topic_state=topic_state,
            continuation=continuation,
            bot_relevance=bot_relevance,
            open_topic=open_topic,
            other_directed=other_directed,
            reason=reason,
            topic=topic,
            reaction=reaction,
            proactive_answered=answered,
        ),
        ensure_ascii=False,
    )


def meme_selection(tag="", evidence=""):
    return json.dumps(
        dict(meme_tag=tag, meme_evidence=evidence, reason="matched" if tag else "no_match"),
        ensure_ascii=False,
    )


class FakeLLM:
    def __init__(self):
        self.responses = deque()
        self.decision_responses = deque()
        self.meme_responses = deque()
        self.calls = []
        self.call_options = []
        self.closed = False
        self.fail = False

    async def chat_json(self, messages, **kwargs):
        self.calls.append(messages)
        self.call_options.append(kwargs)
        if self.fail:
            raise RuntimeError("fixture model failure")
        props = (kwargs.get("response_schema") or {}).get("properties", {})
        if "memory_query" in props:
            payload = json.loads(messages[-1]["content"])
            explicit = {r["sender_open_id"] for r in payload["current"] if r.get("sender_open_id")}
            explicit.update(m["open_id"] for r in payload["current"] for m in r.get("mentions", []))
            return (
                self.decision_responses.popleft()
                if self.decision_responses
                else dialogue_decision(sorted(explicit))
            )
        if "meme_evidence" in props:
            return self.meme_responses.popleft() if self.meme_responses else meme_selection()
        return (
            self.responses.popleft()
            if self.responses
            else json.dumps(
                {
                    "reply_mode": "reaction",
                    "reply": "在呢",
                    "speaker_name": "",
                },
                ensure_ascii=False,
            )
        )

    @property
    def chat_calls(self):
        return [
            messages
            for messages, opts in zip(self.calls, self.call_options, strict=True)
            if not opts.get("decision")
        ]

    async def embed_texts(self, texts, **kwargs):
        return [[1.0, 0.0, 0.0] for _ in texts]

    async def embed_text(self, text, **kwargs):
        return [1.0, 0.0, 0.0]

    async def caption_image(self, image_bytes, mime_type="image/png"):
        return "一个蓝色的玩具"

    async def generate_image(self, prompt):
        return None

    async def close(self):
        self.closed = True


class FakeFeishu:
    def __init__(self):
        self.calls = []
        self.fail = ""
        self.closed = False
        # Display names and reactions are recorded apart from delivery calls.
        self.member_names = {}
        self.member_calls = []
        self.reactions = []
        self.uploaded_images = {}

    async def is_in_chat(self, chat_id):
        return True

    async def chat_member_names(self, chat_id):
        self.member_calls.append(chat_id)
        if self.fail == "members":
            raise RuntimeError("fixture member lookup failure")
        return dict(self.member_names)

    async def add_reaction(self, message_id, emoji_type):
        if self.fail == "reaction":
            raise RuntimeError("fixture reaction failure")
        self.reactions.append(("add", message_id, emoji_type))
        return f"reaction-{message_id}"

    async def delete_reaction(self, message_id, reaction_id):
        self.reactions.append(("delete", message_id, reaction_id))

    async def download_uploaded_image(self, image_key):
        return self.uploaded_images.get(image_key)

    def record(self, name, *args):
        if self.fail == name:
            if name in {"card", "text"}:
                raise DeliveryRejected("fixture delivery rejected")
            raise RuntimeError("fixture delivery failure")
        self.calls.append((name, *args))

    async def get_bot_open_id(self):
        self.record("identity")
        return "bot-id"

    async def send_text(self, chat_id, text, **kwargs):
        self.record("text", chat_id, text)
        return f"text-message-{len(self.calls)}"

    async def reply_text(self, message_id, text, **kwargs):
        self.record("reply", message_id, text)
        return f"reply-message-{len(self.calls)}"

    async def send_image(self, chat_id, image_key, **kwargs):
        self.record("image", chat_id, image_key)
        return "image-message"

    async def upload_image(self, image):
        self.record("upload", len(image))
        return "image-key"

    async def download_image(self, message_id, key):
        self.record("download", message_id, key)
        return b"\x89PNG\r\n\x1a\nfixture"

    async def send_card(self, chat_id, card, **kwargs):
        self.record("card", chat_id, card)
        return "card-message"

    async def close(self):
        self.closed = True


def container(db_path):
    config = replace(
        make_config(db_path),
        reply_debounce_sec=0,
    )
    llm, feishu = FakeLLM(), FakeFeishu()
    with (
        patch("dafeiyu.app.LLMClient", return_value=llm),
        patch("dafeiyu.app.FeishuClient", return_value=feishu),
    ):
        return build_container(config)


def event(
    text,
    *,
    sender="alice",
    name="大肥鱼",
    message_id="message-1",
    chat_type="group",
    mention=True,
    message_type="text",
):
    return {
        "sender": {"sender_type": "user", "sender_id": {"open_id": sender}},
        "message": {
            "message_id": message_id,
            "chat_id": "chat-fixture",
            "chat_type": chat_type,
            "message_type": message_type,
            "content": json.dumps(
                {"text": text} if message_type == "text" else text, ensure_ascii=False
            ),
            "mentions": [{"key": "@_bot", "name": name, "id": {"open_id": "bot-id"}}]
            if mention
            else [],
        },
    }
