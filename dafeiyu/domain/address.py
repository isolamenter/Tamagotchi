"""Current forms of address, separate from historical identity clues."""

import re
from dataclasses import dataclass, field

OPS = ["prefer", "ban", "allow", "ban_display", "allow_display"]
ADDRESS_CHANGES = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "op": {
                "type": "string",
                "enum": OPS,
            },
            "name": {"type": "string"},
            "quote": {"type": "string"},
        },
        "required": ["index", "op", "name", "quote"],
    },
}


@dataclass
class Address:
    preferred: str = ""
    banned: set[str] = field(default_factory=set)
    hide_display: bool = False
    hidden_names: set[str] = field(default_factory=set)

    def apply(self, op: str, name: str, display: str) -> None:
        if op == "prefer":
            self.preferred = name
        elif op == "ban":
            self.banned.add(name)
        elif op == "allow":
            self.banned.discard(name)
        elif op == "ban_display":
            self.hide_display = True
            if display:
                self.hidden_names.add(display)
        elif op == "allow_display":
            self.hide_display = False
            self.hidden_names.clear()

    def forbidden(self, display: str) -> set[str]:
        return (
            self.banned
            | self.hidden_names
            | ({display} if self.hide_display and display else set())
        )

    def choice(self, display: str) -> str:
        forbidden = self.forbidden(display)
        return next((n for n in (self.preferred, display) if n and n not in forbidden), "")


# A valid substring can still be another person's words or address request.
_QUOTED = re.compile(r'“[^”]*”|「[^」]*」|"[^"]*"|『[^』]*』')
_OTHER = re.compile(r"(?:叫|喊|称呼|称作|直呼|管)\s*(?:他|她|对方|别人|@)")
_SELF = re.compile(r"(?:叫|喊|称呼|直呼|管|唤)\s*我|我(?:的)?(?:名字|昵称|姓名|称呼)")


@dataclass
class AddressGuard:
    forbidden: set[str]
    allowed: set[str]

    def blocks(self, text: str) -> bool:
        """Do not count a short old name embedded in an approved longer nickname."""
        for name in self.forbidden:
            if name not in text:
                continue
            check = text
            for other in self.allowed:
                if name in other:
                    check = check.replace(other, " ")
            if len(name) == 1:
                if re.search(
                    r"(?:^|[\s，、。！？：‘“]|叫|喊|称呼)"
                    + re.escape(name)
                    + r"(?=$|[\s，、。！？’”呀啊～])",
                    check,
                ):
                    return True
            elif name in check:
                return True
        return False


_NEGATIVE_CALL = (
    r"(?:别|不要|不许|不能|禁止|不可以|不准)(?:再|直接|再直接)?(?:叫|喊|称呼|直呼)我(?:的)?"
)
_DISPLAY = r"(?:名字|姓名|全名|真名|本名|展示名|实名)"


def _check_request(text: str, quote: str, op: str, name: str, mentioned: bool) -> None:
    # Check the complete message too: a model-selected quote can omit a negation or speaker.
    outside = _QUOTED.sub("", text)
    if (
        _OTHER.search(quote)
        or (quote not in outside and not _SELF.search(outside))
        or ((mentioned or _OTHER.search(outside)) and not _SELF.search(outside))
    ):
        raise ValueError("unconfirmed address owner")
    if op == "allow_display" and not re.search(_DISPLAY, quote):
        raise ValueError("display permission not explicit")
    if op in ("prefer", "allow", "allow_display"):
        target = re.escape(name) if name else _DISPLAY
        # Match the whole rejected form: "别叫我小林子，叫我小林" permits the shorter name.
        target = r'[\s“「『"]*' + target + r'(?=$|[\s”」』"。！？!?,，、；;]|了|吧)'
        denied = re.search(_NEGATIVE_CALL + target, text)
        if denied and not re.search(
            r"(?:可以|允许|同意)(?:再|直接|重新)?(?:叫|喊|称呼|直呼)我(?:的)?" + target,
            text[denied.end() :],
        ):
            raise ValueError("address contradicts explicit ban")


def validate_changes(changes, items):
    """Bind operations only to the indicated sender's own persisted text."""
    grouped = {}
    if not isinstance(changes, tuple | list) or len(changes) > 4 * len(items):
        raise ValueError("invalid change count")
    for change in changes:
        if not isinstance(change, dict) or set(change) != {"index", "op", "name", "quote"}:
            raise ValueError("invalid change")
        i, op, name, quote = (change[k] for k in ("index", "op", "name", "quote"))
        if type(i) is not int or not 1 <= i <= len(items):
            raise ValueError("invalid source")
        item = items[i - 1]
        text = item.evidence_text if item.evidence_text is not None else item.text
        if (
            not item.sender_open_id
            or not item.message_id
            or not item.direct
            or item.content_kind not in ("text", "post")
            or item.media_source_id
            or op not in OPS
            or not isinstance(name, str)
            or len(name) > 80
            or name != name.strip()
            or not isinstance(quote, str)
            or not quote.strip()
            or quote not in text
            or name not in quote
            or (not name) != op.endswith("display")
        ):
            raise ValueError("unsupported address change")
        _check_request(text, quote, op, name, bool(item.mentions))
        ops = grouped.setdefault(i - 1, [])
        if any(
            (other == op == "prefer") or (other != "prefer" and op != "prefer" and n == name)
            for other, n, _ in ops
        ):
            raise ValueError("conflicting changes")
        ops.append((op, name, quote))
    return grouped
