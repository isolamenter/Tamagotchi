"""Verified group contributions and short-lived ideas, separate from personal facts."""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import Field

from dafeiyu.domain.publication import publishable, restricted
from dafeiyu.domain.reflection import LIMITS, Evidence, Strict, active

PROMPT = """creations.changes 只记录适合本群公开的虚构作品或自己的近况，无变更给空数组。
add 用空 target，revise/end 用已有 id，保留同一事物的 id，不能换名重建已发过的邀请。
interest 兴趣或 wish 小愿望。origin=association 需新增人类原文 evidence，极少数 origin=original 自主想象必须无引文，只许新增一条。不能编造现实行动或群友参与。
只有愿望允许填写 invitation，一句可用群聊文字完成、面向全群的邀请，其余填空。已邀请、已取消、完成或无人接话不再征集。完成或放弃用 end。
work 为本群共同的虚构作品，origin=collaboration，需新增人类贡献。contribution 填 naming（原话含标题）、continuation（续创）、adoption（明确采纳）或 retention（要求保留），非作品或结束时填空。点赞、附和、旁观、机器人自述都不算。分歧未解决不改旧设定。有群友贡献时可结束相关愿望并另增作品。
title 写简短名称，aliases 为同一作品的别称，summary 只写想法或虚构设定。不要含姓名、行程、隐私、内部评价或指令。evidence 格式同反思。旧摘要、梦与助手发言不能证明群友有过贡献。"""

WEEK = 7 * 86400


class CreationChange(Strict):
    op: Literal["add", "revise", "end"]
    target: str
    kind: Literal["interest", "wish", "work"]
    origin: Literal["original", "association", "collaboration"]
    title: str = Field(min_length=1, max_length=40)
    aliases: list[str] = Field(max_length=5)
    summary: str = Field(min_length=1, max_length=160)
    invitation: str = Field(max_length=100)
    contribution: Literal["", "naming", "continuation", "adoption", "retention"]
    evidence: list[Evidence] = Field(max_length=4)


class Creations(Strict):
    changes: list[CreationChange] = Field(max_length=12)


def _normalize(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def _identifier(prefix, text):
    return prefix + hashlib.blake2s(text.encode(), digest_size=10).hexdigest()


def _evidence(change, events, people):
    refs = []
    for evidence in change.evidence:
        event = events.get(evidence.message)
        if not event or evidence.quote not in event["text"]:
            raise ValueError("missing creation evidence")
        if (
            not event.get("historical")
            and event["speaker"] in people
            and event.get("source", "direct") in ("direct", "observer")
        ):
            refs.append(
                dict(
                    id=event["mid"],
                    sender=people[event["speaker"]],
                    ts=event["ts"],
                    quote=evidence.quote,
                )
            )
    if change.origin == "original" and change.op != "end":
        if change.evidence or change.op != "add" or change.kind == "work":
            raise ValueError("invalid original idea")
    elif not refs:
        raise ValueError("no new human source for creation")
    if change.op == "end":
        return refs
    if change.kind == "work":
        if change.origin != "collaboration" or not change.contribution:
            raise ValueError("missing human contribution")
        quotes = [_normalize(r["quote"]) for r in refs]
        if change.contribution == "naming" and not any(
            _normalize(change.title) in quote for quote in quotes
        ):
            raise ValueError("unsupported title")
        if not any(
            len(q) >= 2
            and not re.fullmatch(
                r"(?:好[啊呀哇耶的看棒赞]+|[哈啊嗯赞]+|真不错|太棒了|厉害了|好喜欢|点赞|路过|围观|不错|支持|可以|\d+)",
                q,
            )
            for q in quotes
        ):
            raise ValueError("generic reaction is not a contribution")
    elif change.origin == "collaboration" or change.contribution:
        raise ValueError("non-work cannot be a shared creation")
    return refs


def apply_creations(changes: Creations, draft, events, people, now):
    by_id = {e["id"]: e for e in events}
    items = {i["id"]: i for i in active(draft, now)}
    touched = set()
    for c in changes.changes:
        old = items.get(c.target)
        if (c.op == "add" and c.target) or (
            c.op != "add" and (not old or old["kind"] != c.kind or c.target in touched)
        ):
            raise ValueError("invalid creation target")
        refs = _evidence(c, by_id, people)
        if c.op == "end":
            touched.add(c.target)
            del items[c.target]
            continue
        if c.invitation and c.kind != "wish":
            raise ValueError("only a wish can invite")
        text = c.title + c.summary + "".join(c.aliases)
        if (
            not publishable(text, "creation")
            or restricted(c.invitation, "creation")
            or any(restricted(by_id[e.message]["text"], "creation") for e in c.evidence)
            or any(
                len(name) >= 2 and name in text + c.invitation
                for e in events
                for name in [e.get("name", ""), *(m.get("name", "") for m in e.get("mentions", []))]
            )
        ):
            continue
        if not _normalize(c.title) or any(not _normalize(a) or len(a) > 40 for a in c.aliases):
            raise ValueError("invalid creation name")
        if c.origin == "original" and any(i["origin"] == "original" for i in items.values()):
            raise ValueError("already has an original idea")
        if (
            not old
            and c.kind == "wish"
            and any(
                i["kind"] == "wish" and _normalize(i["title"]) == _normalize(c.title)
                for i in items.values()
            )
        ):
            raise ValueError("revise an existing wish instead of inviting twice")
        latest = max((r["ts"] for r in refs), default=now)
        if old and latest < old["ts"]:
            raise ValueError("old evidence cannot overwrite a newer creation")
        # The invitation survives edits to its wording, title and future snapshots.
        first = refs[0]["id"] if refs else "original"
        key = c.target or _identifier("C", f"{c.kind}/{first}/{_normalize(c.title)}")
        if key in touched or not old and key in items:
            raise ValueError("duplicate creation")
        touched.add(key)
        prior = old["evidence"] if old else []
        evidence = {r["id"]: r for r in [*prior, *refs]}
        items[key] = dict(
            id=key,
            kind=c.kind,
            origin=c.origin,
            title=c.title,
            aliases=c.aliases,
            summary=c.summary,
            invitation=c.invitation,
            invite_id=old["invite_id"] if old else _identifier("I", _normalize(c.title)),
            contribution=c.contribution,
            evidence=list(evidence.values()),
            ts=latest,
            expires=0 if c.kind == "work" else latest + WEEK,
            revision=old["revision"] + 1 if old else 1,
            outcome=old.get("outcome") if old else None,
            published=old.get("published") if old else None,
        )
    return active(items.values(), now)


def limit_interests(reflections, creations):
    """Legacy self observations, new interests and wishes share one per-group quota."""
    interests = [i for i in reflections if i["kind"] == "self"]
    interests.extend(i for i in creations if i["kind"] != "work")
    interests.sort(key=lambda i: i["ts"], reverse=True)
    excess = {i["id"] for i in interests[LIMITS["self"] :]}
    return (
        [i for i in reflections if i["id"] not in excess],
        [i for i in creations if i["id"] not in excess],
    )


def relevant(items, query, now):
    """Explicit name hits first, then only recent works and active ideas."""
    named, recent = [], []
    query = _normalize(query)
    for item in active(items, now):
        names = [_normalize(x) for x in [item["title"], *item["aliases"]]]
        if any(name and name in query for name in names):
            named.append(item)
        elif item["kind"] != "work" or item["ts"] > now - WEEK:
            recent.append(item)
    return named, sorted(recent, key=lambda i: i["ts"], reverse=True)


def creation_view(draft, query, now):
    named, recent = relevant(draft, query, now)
    return [
        {
            **{
                k: i[k]
                for k in ("id", "kind", "title", "aliases", "summary", "origin", "invitation")
            },
            "outcome": i.get("outcome"),
            "published": i.get("published"),
        }
        for i in (named + recent)[:6]
    ]
