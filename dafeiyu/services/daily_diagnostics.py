"""Bounded daily-review diagnostics. Never format a model or database exception."""

import json
import logging
from dataclasses import dataclass

from pydantic import ValidationError

from dafeiyu.domain.daily_life import SCHEMA

log = logging.getLogger("dafeiyu")

# Only these exact, application-defined validation messages may select a rule.
# Unknown failures still have a source location. Do not pattern-match free text.
_RULES = {
    "expected aliases, cards and diary": "fact_shape",
    "invalid result list": "fact_list",
    "evidence required": "evidence_required",
    "invalid evidence": "evidence_shape",
    "source outside snapshot": "evidence_outside_snapshot",
    "unsupported evidence quote": "evidence_quote_mismatch",
    "invalid evidence relation": "evidence_relation",
    "reporter is not the subject": "evidence_reporter_mismatch",
    "invalid alias fields": "alias_shape",
    "unknown subject": "alias_subject",
    "invalid alias": "alias_text",
    "invalid alias status": "alias_status",
    "alias has no observed text or platform mention provenance": "alias_provenance",
    "unanchored confirmed identity": "alias_unanchored",
    "only subject can retire their alias": "alias_retirement",
    "conflicting duplicate alias": "alias_conflict",
    "invalid memory fields": "card_shape",
    "unknown memory subject": "card_subject",
    "daily memory must be human-grounded": "card_kind",
    "empty memory": "card_empty",
    "invalid memory text": "card_text",
    "invalid profile subjects": "profile_subjects",
    "invalid profile key": "profile_key",
    "invalid confidence": "profile_confidence",
    "invalid ttl_days": "profile_expiry",
    "profile requires one grounded subject and supported category": "profile_scope",
    "invalid supersession": "replacement_shape",
    "superseded fact outside subject snapshot": "replacement_scope",
    "unanchored memory subjects; leave unresolved instead": "card_unanchored",
    "uncertain or third-party claim cannot replace a profile fact": "replacement_provenance",
    "duplicate fact replacement": "replacement_duplicate",
    "conflicting replacement": "replacement_conflict",
    "stale or cross-subject supersession": "replacement_stale",
    "invalid reflection target": "reflection_target",
    "unknown reflection subject": "reflection_subject",
    "invalid reflection scope": "reflection_scope",
    "changed reflection scope": "reflection_changed_scope",
    "missing reflection evidence": "reflection_quote_mismatch",
    "unverified reflection": "reflection_missing_human",
    "missing scope": "reflection_missing_scope",
    "missing independent dates": "reflection_independent_dates",
    "missing group evidence": "reflection_group_evidence",
    "invalid reflection interval": "reflection_interval",
    "duplicate reflection key": "reflection_duplicate",
    "missing creation evidence": "creation_quote_mismatch",
    "invalid original idea": "creation_original",
    "no new human source for creation": "creation_missing_human",
    "missing human contribution": "creation_contribution",
    "unsupported title": "creation_title",
    "generic reaction is not a contribution": "creation_generic_reaction",
    "non-work cannot be a shared creation": "creation_kind",
    "invalid creation target": "creation_target",
    "only a wish can invite": "creation_invite",
    "invalid creation name": "creation_name",
    "already has an original idea": "creation_original_limit",
    "revise an existing wish instead of inviting twice": "creation_repeat_invite",
    "old evidence cannot overwrite a newer creation": "creation_old_evidence",
    "duplicate creation": "creation_duplicate",
    "stale life checkpoint": "checkpoint_stale",
    "stale life watermarks": "watermarks_stale",
    "stale reflection": "reflection_stale",
    "duplicate public snapshot": "publication_duplicate",
}
_FIELDS = {
    field for model in (SCHEMA, *SCHEMA["$defs"].values()) for field in model.get("properties", {})
}
_TYPES = {
    "extra_forbidden",
    "missing",
    "too_long",
    "too_short",
    "literal_error",
    "string_too_long",
    "string_too_short",
    "string_pattern_mismatch",
    "string_type",
    "int_type",
    "list_type",
    "model_type",
    "json_invalid",
}


def _reason(exc, stage, origin):
    if isinstance(exc, json.JSONDecodeError):
        return "json_invalid", f"position_{exc.pos}"
    if isinstance(exc, ValidationError):
        errors = exc.errors(include_input=False, include_context=False, include_url=False)
        if errors:
            first = errors[0]
            # Pydantic reports both union branches. If the operation selected end,
            # diagnose its fields instead of reporting the other branch's op.
            if first["loc"][2:] == ("ActiveChange", "op"):
                first = next(
                    (e for e in errors if e["loc"][:3] == (*first["loc"][:2], "EndChange")),
                    first,
                )
            kind = first["type"]
            loc = first["loc"]
            if (
                len(loc) >= 4
                and loc[0] == "changes"
                and type(loc[1]) is int
                and 0 <= loc[1] < 1000
                and loc[2] in {"ActiveChange", "EndChange"}
            ):
                if (
                    loc[2] == "ActiveChange"
                    and loc[3] in {"cue", "effect", "stop"}
                    and kind in {"missing", "string_too_short", "string_pattern_mismatch"}
                ):
                    return "reflection_missing_scope", f"changes.{loc[1]}.{loc[3]}"
                loc = (*loc[:2], *loc[3:])
            if kind == "extra_forbidden":
                loc = loc[:-1]  # The unknown property name is itself untrusted input.
            path = ".".join(
                str(k) if type(k) is int and 0 <= k < 1000 else k if k in _FIELDS else "_"
                for k in loc[:8]
            )
            return kind if kind in _TYPES else "schema_invalid", path or "root"
    if stage == "validate" and type(exc) is KeyError:
        return "proposal_lookup", "-"
    if origin == ("dafeiyu.domain.reflection", "midnight") and type(exc) is ValueError:
        return "reflection_date", "-"
    if (
        stage in {"validate", "checkpoint"}
        and type(exc) is ValueError
        and len(exc.args) == 1
        and type(exc.args[0]) is str
    ):
        return _RULES.get(exc.args[0], "unknown"), "-"
    return "unknown", "-"


@dataclass
class DailyAttempt:
    """Request-local only. No prompts, responses or diagnostic state in checkpoints."""

    stage: str = "freeze"
    step: int = 0
    calls: int = 0

    def report(self, cid, exc):
        source = "unknown"
        origin = None
        tb = exc.__traceback__
        while tb is not None:
            module = tb.tb_frame.f_globals.get("__name__", "")
            if module.startswith("dafeiyu."):
                source = f"{module}:{tb.tb_lineno}"
                origin = (module, tb.tb_frame.f_code.co_name)
            tb = tb.tb_next
        rule, field = _reason(exc, self.stage, origin)
        log.warning(
            "daily life failed conversation=%d error=%s stage=%s step=%d calls=%d "
            "rule=%s field=%s source=%s",
            cid,
            type(exc).__name__,
            self.stage,
            self.step,
            self.calls,
            rule,
            field,
            source,
        )
