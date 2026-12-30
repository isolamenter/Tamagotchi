"""Shared Feishu cards carry only public text and opaque action handles."""

from datetime import datetime, timedelta, timezone

from dafeiyu.domain.publication import publishable, restricted

DAY = 86400


def check_text(text: str, *, entry=False, limit=40):
    if (
        not isinstance(text, str)
        or not 1 <= len(text.strip()) <= limit
        or not text.isprintable()
        or any(ch in text for ch in "<>")
        or restricted(text, "creation")
        or (entry and not publishable(text, "creation"))
    ):
        raise ValueError("请填写简短的公开内容，避免姓名、联系方式和隐私")
    return text.strip()


def _plain(text):
    return {"tag": "plain_text", "content": text}


def _button(campaign, text, op, **values):
    return {
        "tag": "button",
        "text": _plain(text),
        "behaviors": [
            {"type": "callback", "value": {"campaign": campaign["id"], "op": op, **values}}
        ],
    }


def card(campaign, offset, link=""):
    c = campaign
    naming = c["kind"] == "naming"
    elements = []
    if c["status"] == "open":
        zone = timezone(timedelta(hours=offset))
        deadline = datetime.fromtimestamp(c["deadline"], zone).strftime("%m月%d日 %H:%M")
        hint = (
            "提交即同意被选中的名字作为本群共同作品匿名公开。请勿填写个人信息。"
            if naming
            else "每人一票，结束后仅公布统计。"
        )
        elements.append({"tag": "div", "text": _plain(f"{deadline} 截止，可改可撤。{hint}")})
        if naming:
            elements.append(
                {
                    "tag": "form",
                    "name": "naming",
                    "elements": [
                        {
                            "tag": "input",
                            "name": "entry",
                            "required": True,
                            "placeholder": _plain("写下你想到的名字，最多 40 字"),
                        },
                        dict(
                            _button(c, "提交名字", "submit"),
                            name="save",
                            form_action_type="submit",
                            type="primary",
                        ),
                    ],
                }
            )
        else:
            elements.extend(
                _button(c, option, "vote", choice=i) for i, option in enumerate(c["options"])
            )
        elements.append(_button(c, "查看我的投稿" if naming else "查看我的选择", "show"))
        elements.append(_button(c, "撤回投稿" if naming else "撤回投票", "withdraw"))
    else:
        label = "已截止，等待选定名字" if c["status"] == "review" else "已结束"
        if c["result"]:
            label = ("选中的名字是 " if naming else "投票结果\n") + c["result"]
        elements.append({"tag": "div", "text": _plain(label)})
    elements.append({"tag": "div", "text": _plain(f"已有 {c['participants']} 人参与")})
    if link:
        elements.append(
            {
                "tag": "button",
                "text": _plain("去小屋看看"),
                "behaviors": [{"type": "open_url", "default_url": link}],
            }
        )
    return {
        "schema": "2.0",
        "config": {"update_multi": True, "enable_forward": False},
        "header": {"title": _plain(c["title"]), "template": "turquoise"},
        "body": {"elements": elements},
    }
