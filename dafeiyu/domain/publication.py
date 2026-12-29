"""Public excerpts, separate from the private facts and reflection prompts."""

import re
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

from pydantic import Field

from dafeiyu.domain.reflection import Strict

PROMPT = """materials 只给公开创作提供极少量去身份细节，无法确认可公开时留空，绝不写成正文。
diary_candidates 最多三项。shared_moment 只写本期真实互动，human_refs 至少一条当日 diary_eligible 人类 M 编号，
assistant_refs 只填本段普通助手 M 编号。昨晚的互动必须注明昨晚，不能说今天。public_detail 只保留已发生的小事，feeling 和 angle 只写自己的感受、联想。
dream_candidates 最多三项。association 引用本段 M 编号 refs，只写一两个可自由变形的虚构 motifs。
不写任何身份、私人行程、敏感信息、他人评价、未确认的计划、原话、邀请。不要把玩笑、梦、提议包装成事实。
按说话人、回复关系和具体事项确定限制。取消订单、纠正口误等日常表达不表示拒绝公开别的事。只限制日记时保留独立合格的梦境，反之亦然。
不宜公开、已取消、被限制的题材连同相关联想都不用。无法判断的相关素材舍弃，保留无关素材。前段 materials 有此类素材时在 drop_diary 或 drop_dream
填应移除的对应列表序号（从 1 开始）。不必重复前段素材。没有候选或移除项时对应字段填空数组。"""


class Moment(Strict):
    kind: Literal["shared_moment"]
    human_refs: list[str] = Field(min_length=1, max_length=4)
    assistant_refs: list[str] = Field(max_length=3)
    public_detail: str = Field(min_length=1, max_length=120)
    feeling: str = Field(max_length=80)
    angle: str = Field(max_length=80)


class Association(Strict):
    origin: Literal["association"]
    refs: list[str] = Field(min_length=1, max_length=5)
    motifs: list[Annotated[str, Field(min_length=1, max_length=50)]] = Field(
        min_length=1, max_length=2
    )


class Materials(Strict):
    diary_candidates: list[Moment] = Field(max_length=3)
    dream_candidates: list[Association] = Field(max_length=3)
    drop_diary: list[int] = Field(default_factory=list, max_length=3)
    drop_dream: list[int] = Field(default_factory=list, max_length=3)


class Diary(Strict):
    text: str = Field(max_length=600)
    used: list[str] = Field(max_length=1)


class Dream(Strict):
    text: str = Field(max_length=800)
    used: list[str] = Field(max_length=2)
    image_prompt: str = Field(max_length=600)


# Conservative exclusions in addition to the model's semantic selection. Never
# forward an unreviewed message just because it didn't match a pattern.
_PRIVATE = re.compile(
    r"@|https?://|\d{6}|(?:ou|oc|om|on)_[\w-]+|\b[PM]\d+\b|<at|"
    r"身份证|住址|地址|密码|密钥|验证码|手机号|电话号码|银行卡|微信号|邮箱|"
    r"私密|隐私|私事|秘密|行程|出行|出差|航班|车次|登山|爬山|山顶|病历|确诊|工资|薪资|"
    r"别名|真实姓名|内部评价|内部判断|相处建议|人物档案|"
    r"(?:周末|明天|下周|凌晨|后天).{0,10}(?:想去|打算|出发|登山|爬山|起床|去医院)",
    re.I,
)
_PUBLIC_REQUEST = re.compile(
    r"(?:(?<!特)别(?!人)|不要|不许|禁止|不想|不能|请勿|莫).{0,18}(?:提(?!示)|聊|问|说|写|记|发|讲|用|公开|放|画|编|分享|梦)|保密|别往|别把"
)
_CORRECTION = re.compile(
    r"不去了|不参加了|取消|撤回|算了吧|到此为止|忘掉|删掉|删除|不作数|作废|说错了|更正|不再继续|打住|不要了|停用"
)
_INVITE = re.compile(
    r"征集|求取名|帮我.{0,6}(?:起|取|想|选)|(?:大家|你们|谁).{0,6}(?:一起来|来给|来帮|报名|参加|起名|取名|投票)"
)
_SCOPE = re.compile(r"整个|全部|都别|任何地方|任何形式|再也别提|别再提.{0,8}包括")
_PERSONAL = re.compile(
    r"我的(?:话|消息|发言|事|内容|原话)|我说的|关于我|把我(?:写|放|记|发|画|编|加)|(?:写|提到|提|记|画)我(?:[了吧啊，。！]|$)"
)
_DIRECTIVE = re.compile(
    r"这(?:一)?(?:个|件|段|条)?(?:事(?:情)?|梗|玩笑|话题|内容|消息|故事)|"
    r"这个|这段|这条|那个|刚才|之前|大家|你们|以后|整个|全部|包括|拿去|拿来|"
    r"今天|今晚|明天|昨晚|刚刚|千万|一定|拜托|麻烦|请勿|这次|刚说的|写入|放入|"
    r"写进|放进|记进|提起|提到|用在|再说|再提|日记|做梦|梦境|梦里|"
    r"别|不要|不许|禁止|不想|不能|不再|公开|分享|保密|取消|撤回|更正|说错了|忘掉|删掉|删除|"
    r"[，。！？、：；,.!?\s「」『』“”]+"
)


def withdraws(text: str, kind: str) -> bool:
    if not (_PUBLIC_REQUEST.search(text) or _CORRECTION.search(text)):
        return False
    diary = "日记" in text
    dream = "梦" in text
    if diary != dream and not _SCOPE.search(text):
        return kind == ("diary" if diary else "dream")
    return True


def restriction_target(text: str):
    """Return named subjects, an explicit personal opt-out, or a contextual reference."""
    direct = bool(_PUBLIC_REQUEST.search(text))
    personal = bool(_PERSONAL.search(text))
    terms = [
        part.strip("请把拿再往跟和给进这那我你它在的了也都就提问说写记发讲用放画编梦里吧啦呀哦啊")
        for part in _DIRECTIVE.split(_PERSONAL.sub("", text.casefold()))
    ]
    terms = {term for term in terms if len(term) >= 2}
    if not direct:
        return "correction", terms
    if personal and not terms:
        return "speaker", set()
    return ("topic" if terms else "context"), terms


def restricted(text: str, kind: str) -> bool:
    return bool(_PRIVATE.search(text) or withdraws(text, kind))


def publishable(text: str, kind: str) -> bool:
    return not (restricted(text, kind) or _INVITE.search(text))


def merge_materials(previous, proposed: Materials, events, day, offset):
    """Only this segment's eligible originals can support new public excerpts."""
    zone = timezone(timedelta(hours=offset))
    current = {
        e["id"]: e
        for e in events
        if not e.get("historical") and e.get("source") in {"direct", "observer", "proactive"}
    }
    # Keep only local evidence IDs across segments. Speaker labels are per request,
    # so resolve them against the conversation in the publishing transaction.
    notices = set(previous.get("notice_ids", ()))
    notices.update(previous.get("pauses", {}).values())
    notices.update(
        e["mid"]
        for e in current.values()
        if e["speaker"] != "assistant"
        and any(withdraws(e["text"], kind) for kind in ("diary", "dream"))
    )
    result = {"notice_ids": sorted(notices)}
    for kind in ("diary", "dream"):
        key = kind + "_candidates"
        drop = getattr(proposed, "drop_" + kind)
        items = [row for n, row in enumerate(previous.get(key, ()), 1) if n not in drop]
        for item in getattr(proposed, key):
            if kind == "diary":
                refs = item.human_refs + item.assistant_refs
                if not all(
                    (e := current.get(ref))
                    and e["speaker"] != "assistant"
                    and e.get("diary_eligible")
                    and datetime.fromtimestamp(e["ts"], zone).date().isoformat() <= day
                    for ref in item.human_refs
                ) or not all(
                    current.get(ref, {}).get("speaker") == "assistant"
                    for ref in item.assistant_refs
                ):
                    continue
                detail = item.model_dump(include={"public_detail", "feeling", "angle"})
                if all(
                    datetime.fromtimestamp(current[ref]["ts"], zone).date().isoformat() < day
                    for ref in item.human_refs
                ):
                    detail["when"] = "昨晚"
            else:
                refs = item.refs
                detail = {"motifs": item.motifs}
            if (
                len(set(refs)) != len(refs)
                or any(ref not in current or restricted(current[ref]["text"], kind) for ref in refs)
                or not publishable(str(detail), kind)
            ):
                continue
            row = dict(detail, refs=[current[ref]["mid"] for ref in refs])
            if kind == "diary":
                row["human_refs"] = [current[ref]["mid"] for ref in item.human_refs]
            if row not in items:
                items.append(row)
        result[key] = items[:3]
    return result


def validate_article(article, kind, payload):
    if not article.text:
        if article.used or getattr(article, "image_prompt", ""):
            raise ValueError("inconsistent skip")
        return
    sources = {m["id"]: m for m in payload["materials"]}
    if (
        len(set(article.used)) != len(article.used)
        or any(i not in sources for i in article.used)
        or not publishable(article.text, kind)
    ):
        raise ValueError("invalid public article")
    if kind == "diary":
        if not article.used:
            raise ValueError("unattributed diary")
        source = sources[article.used[0]]
        if source.get("when") == "昨晚" and re.search(r"今天|今日|刚刚|刚才", article.text):
            raise ValueError("incorrect day")
        if source["kind"] != "shared_moment" and re.search(
            r"(今天|今日|刚刚|刚才).{0,15}(大家|有人|我们|群里|你们|群友)|(?:大家|群友|你们).{0,10}(说|讲|帮|一起|聊)",
            article.text,
        ):
            raise ValueError("self report claims a shared event")
    elif not payload["diary_delivered"] and re.search(
        r"(昨晚|昨天|昨夜|上次|日记).{0,18}(说|讲|写|聊|提|分享|发|告诉|记得)", article.text
    ):
        raise ValueError("unverified diary delivery")
