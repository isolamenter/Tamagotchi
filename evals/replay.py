"""Isolated offline replay runner for dialogue_cases.json and roleplay scenarios.

Calls the configured LLM provider directly without connecting to Feishu or touching any
production database. Only run when model usage has been explicitly authorized.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dafeiyu.config import AppConfig, load_config  # noqa: E402
from dafeiyu.domain.consolidation import PROMPT as CONSOLIDATION_PROMPT  # noqa: E402
from dafeiyu.domain.consolidation import validate_result  # noqa: E402
from dafeiyu.domain.conversation import ConversationContext  # noqa: E402
from dafeiyu.domain.meme import MEME_SELECTION_SCHEMA  # noqa: E402
from dafeiyu.domain.memory import MemoryDomain  # noqa: E402
from dafeiyu.domain.participation import (  # noqa: E402
    PARTICIPATION_JSON_SCHEMA,
    PROACTIVE_REACTIONS,
    compute_participation_score,
    decide,
)
from dafeiyu.domain.reply import ConversationDecision, GeneratedReply, reply_json_schema  # noqa: E402
from dafeiyu.domain.state import StateDomain  # noqa: E402
from dafeiyu.domain.style import StyleDomain  # noqa: E402
from dafeiyu.integrations.llm_client import LLMClient  # noqa: E402
from dafeiyu.repositories.identity_repo import IdentityRepository  # noqa: E402
from dafeiyu.repositories.sqlite import Database  # noqa: E402
from evals.review import DEFAULT_CASES, validate_cases  # noqa: E402

_MARKDOWN_RE = re.compile(r"(^|\n)\s*(#{1,6}\s|[-*]\s)|\*\*[^*\n]+\*\*")
_PERSON_ID_RE = re.compile(r"\bP[1-9]\d*\b")


def load_env_file(path: Path) -> dict[str, str]:
    env = dict(os.environ)
    if not path.is_file():
        return env
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        env.setdefault(key, value)
    return env


def build_eval_config(env_path: Path) -> AppConfig:
    env = load_env_file(env_path)
    # Feishu credentials are never used by offline replay; fill inert placeholders if absent.
    env.setdefault("FEISHU_APP_ID", "offline-eval-app")
    env.setdefault("FEISHU_APP_SECRET", "offline-eval-secret")
    env.setdefault("FEISHU_VERIFICATION_TOKEN", "offline-eval-token")
    return load_config(env)


async def run_reply_case(
    case: dict,
    config: AppConfig,
    llm: LLMClient,
    context: ConversationContext,
    memory_domain: MemoryDomain,
    style_domain: StyleDomain,
    *,
    now: float,
) -> dict:
    participants = case["participants"]
    people: dict[str, str] = {}
    cards = [
        {**card, "id": idx + 1, "created_at": now - 3 * 86400}
        for idx, card in enumerate(case.get("memories") or [])
    ]
    turns = case["turns"]
    history = []
    base_ts = now - len(turns) * 60
    for idx, turn in enumerate(turns[:-1]):
        if turn["role"] == "user":
            sid = turn["speaker_id"]
            history.append(
                {
                    "role": "user",
                    "content": turn["text"],
                    "sender_name": participants[sid],
                    "sender_open_id": sid,
                    "is_observer": not turn["directed_to_bot"],
                    "source": "direct" if turn["directed_to_bot"] else "observer",
                    "mentions": (),
                    "ts": base_ts + idx * 60,
                }
            )
        else:
            history.append(
                {
                    "role": "assistant",
                    "content": turn["text"],
                    "source": "direct",
                    "ts": base_ts + idx * 60,
                }
            )
    final_turn = turns[-1]
    final_sid = final_turn["speaker_id"]
    t0 = time.monotonic()
    decision = ConversationDecision({final_sid})
    if config.settings.get("memory", {}).get("identity_resolve_enabled", True):
        with tempfile.TemporaryDirectory() as directory:
            db = Database(Path(directory) / "eval.db")
            db.init_db()
            decision = await IdentityRepository(db).decide_conversation(
                1,
                llm,
                [{"sender_open_id": final_sid, "text": final_turn["text"][:1000], "mentions": []}],
                history,
                {final_sid},
                prompt=config.dialogue_decision_prompt,
                timeout=config.settings["memory"]["identity_resolve_timeout_sec"],
            )
    decision_elapsed = round(time.monotonic() - t0, 2)
    cards = [
        card
        for card in cards
        if not card.get("subject_ids") or decision.subject_ids.intersection(card["subject_ids"])
    ]
    recall = memory_domain.render_recall_block(cards, people, now=now) if cards else ""
    style_text = style_domain.render_examples_block(final_turn["text"], scope="reply")
    messages = context.base_messages(
        config.system_prompt + recall + decision.notice, history, people
    )
    messages.append({"role": "system", "content": config.json_output_prompt})
    time_notice = context.current_time_notice(now=now)
    tail = "\n".join(
        part
        for part in (time_notice, style_text, config.persona_reinforcement, decision.guidance())
        if part
    )
    messages.append({"role": "system", "content": tail, "_gemini_inline": True})
    messages.append(
        {
            "role": "user",
            "content": context.wrap_user(
                final_turn["text"],
                participants[final_sid],
                people=people,
                sender_open_id=final_sid,
            ),
        }
    )
    if example := context.long_reply_example(decision):
        messages.append({"role": "system", "content": example})
    raw = await llm.chat_json(
        messages,
        max_tokens=config.reply_max_tokens,
        temperature=config.reply_temperature,
        response_schema=reply_json_schema(),
    )
    elapsed = round(time.monotonic() - t0, 2)
    checks: list[str] = []
    contract_ok = True
    parsed = None
    try:
        parsed = GeneratedReply.parse(raw)
        if parsed.mode not in case["expected"]["allowed_reply_modes"]:
            checks.append(f"mode={parsed.mode} not in {case['expected']['allowed_reply_modes']}")
        if _MARKDOWN_RE.search(parsed.text):
            checks.append("contains_markdown")
        if _PERSON_ID_RE.search(parsed.text):
            checks.append("leaked_person_id")
    except Exception as exc:
        contract_ok = False
        checks.append(f"contract_error:{type(exc).__name__}:{exc}")
    meme_result = None
    user_text = final_turn["text"]
    if (
        parsed
        and parsed.mode in {"normal", "reaction"}
        and not config.meme_catalog.opted_out(user_text)
    ):
        started = time.monotonic()
        try:
            selection_raw = await asyncio.wait_for(
                llm.chat_json(
                    config.meme_catalog.selection_messages(user_text, parsed.text),
                    max_tokens=256,
                    temperature=0,
                    decision=True,
                    response_schema=MEME_SELECTION_SCHEMA,
                ),
                timeout=config.meme_review_timeout_sec,
            )
            tag, evidence, reason = config.meme_catalog.parse_selection(
                selection_raw, user_text, parsed.text
            )
            meme_result = {
                "tag": tag if not reason else "",
                "evidence": evidence,
                "reason": reason or "matched",
                "raw": selection_raw,
            }
        except Exception as exc:
            meme_result = {"tag": "", "reason": type(exc).__name__}
        meme_result["elapsed_sec"] = round(time.monotonic() - started, 2)
    return {
        "case_id": case["id"],
        "category": case["category"],
        "title": case["title"],
        "stage": "reply",
        "elapsed_sec": elapsed,
        "decision_elapsed_sec": decision_elapsed,
        "decision": {
            "subject_ids": sorted(decision.subject_ids),
            "intent": decision.intent,
            "reply_mode": decision.reply_mode,
            "memory_query": decision.memory_query,
            "notice": decision.notice,
        },
        "meme_selection": meme_result,
        "contract_ok": contract_ok,
        "warnings": checks,
        "reply_mode": parsed.mode if parsed else "",
        "reply": parsed.text if parsed else "",
        "raw": raw,
    }


async def run_proactive_case(
    case: dict,
    config: AppConfig,
    llm: LLMClient,
    context: ConversationContext,
    state_domain: StateDomain,
    *,
    now: float,
) -> dict:
    participants = case["participants"]
    people: dict[str, str] = {}
    lines = []
    for idx, turn in enumerate(case["turns"]):
        if turn["role"] == "user":
            sid = turn["speaker_id"]
            lines.append(
                ("[新消息] " if idx == len(case["turns"]) - 1 else "[较早消息] ")
                + context.wrap_user(
                    turn["text"],
                    participants[sid],
                    is_observer=True,
                    people=people,
                    sender_open_id=sid,
                )
            )
        else:
            lines.append(f"[较早消息] {config.character_name}: {turn['text']}")
    rows = [{"id": i, "role": turn["role"]} for i, turn in enumerate(case["turns"])]
    lines = [f"[M{len(rows) - i}] {line}" for i, line in enumerate(lines)]
    clock = state_domain.format_local_clock(now)
    user_payload = (
        f"当前时间：{clock}\n"
        + "最近群聊：\n"
        + "\n".join(lines)
        + "\n上次主动话题：\n上次主动话题是否已被人回应：True"
        + "\n若上次未获回应，避免语义重复；不要只比话题字面。只有新消息提供自然参与价值才说话。"
    )
    t0 = time.monotonic()
    raw = await llm.chat_json(
        [
            {"role": "system", "content": config.proactive_eval_prompt},
            {"role": "user", "content": user_payload},
        ],
        max_tokens=500,
        decision=True,
        temperature=0.3,
        response_schema=PARTICIPATION_JSON_SCHEMA,
    )
    elapsed = round(time.monotonic() - t0, 2)
    checks: list[str] = []
    contract_ok = True
    data: dict = {}
    score: float | None = None
    should_speak: bool | None = None
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            data = {}
            raise ValueError("expected an object")
        score, _ = compute_participation_score(data)
        decision = decide(data, rows, {len(rows) - 1}, config.proactive_base_threshold)
        should_speak = decision.action in ("brief", "reply")
        if should_speak != case["expected"]["should_speak"]:
            checks.append(
                f"should_speak={should_speak} (score={score:.2f}) expected={case['expected']['should_speak']}"
            )
        reaction = str(data.get("reaction") or "").strip()
        if reaction and reaction not in PROACTIVE_REACTIONS:
            checks.append(f"unknown_reaction:{reaction}")
    except Exception as exc:
        contract_ok = False
        checks.append(f"contract_error:{type(exc).__name__}:{exc}")
    return {
        "case_id": case["id"],
        "category": case["category"],
        "title": case["title"],
        "stage": "proactive_eval",
        "elapsed_sec": elapsed,
        "contract_ok": contract_ok,
        "warnings": checks,
        "should_speak": should_speak,
        "score": score,
        "reason": data.get("reason", ""),
        "topic": data.get("topic", ""),
        "reaction": data.get("reaction", ""),
        "continuation": data.get("continuation", 0.0),
        "proactive_answered": data.get("proactive_answered", False),
        "raw": raw,
    }


async def run_extra_scenarios(
    config: AppConfig,
    llm: LLMClient,
    context: ConversationContext,
    state_domain: StateDomain,
) -> list[dict]:
    """Exercise new roleplay capabilities: time awareness, quote, dream, diary."""
    results = []

    # 1. Late-night group chat (01:40 local)
    late_night = datetime(2026, 12, 1, 17, 40, tzinfo=UTC).timestamp()  # 01:40 +08
    people: dict[str, str] = {}
    msgs = context.base_messages(config.system_prompt, [], people)
    msgs.append({"role": "system", "content": config.json_output_prompt})
    msgs.append(
        {
            "role": "system",
            "content": "\n".join(
                (
                    context.current_time_notice(now=late_night),
                    config.persona_reinforcement,
                )
            ),
            "_gemini_inline": True,
        }
    )
    msgs.append(
        {
            "role": "user",
            "content": context.wrap_user(
                "睡不着，好饿啊", "", people=people, sender_open_id="u1"
            ),
        }
    )
    raw = await llm.chat_json(
        msgs,
        max_tokens=config.reply_max_tokens,
        temperature=config.reply_temperature,
        response_schema=reply_json_schema(),
    )
    parsed = GeneratedReply.parse(raw)
    results.append(
        {
            "scenario": "late_night_group",
            "reply_mode": parsed.mode,
            "reply": parsed.text,
        }
    )

    # 2. Quoted older message in group chat
    noon = datetime(2026, 12, 1, 4, 10, tzinfo=UTC).timestamp()  # 12:10 +08
    people = {}
    msgs = context.base_messages(
        config.system_prompt,
        [
            {
                "role": "user",
                "content": "大家中午吃什么呀",
                "sender_name": "阿青",
                "sender_open_id": "u2",
                "is_observer": True,
                "ts": noon - 120,
            }
        ],
        people,
    )
    msgs.append({"role": "system", "content": config.json_output_prompt})
    msgs.append(
        {
            "role": "system",
            "content": "\n".join(
                (context.current_time_notice(now=noon), config.persona_reinforcement)
            ),
            "_gemini_inline": True,
        }
    )
    msgs.append(
        {
            "role": "user",
            "content": context.wrap_user(
                "你觉得这个行不行？",
                "小林",
                people=people,
                sender_open_id="u1",
                quoted_context="【引用 阿青 之前的消息：周末想去露营顺便烤鳗鱼】",
            ),
        }
    )
    raw = await llm.chat_json(
        msgs,
        max_tokens=config.reply_max_tokens,
        temperature=config.reply_temperature,
        response_schema=reply_json_schema(),
    )
    parsed = GeneratedReply.parse(raw)
    results.append(
        {
            "scenario": "quoted_message_group",
            "reply_mode": parsed.mode,
            "reply": parsed.text,
        }
    )

    # 3. Dream with anti-repetition & visual spec
    dream_event = next(e for e in config.scheduled_events if e["kind"] == "dream")
    morning = datetime(2026, 12, 1, 2, 0, tzinfo=UTC).timestamp()  # 10:00 +08
    people = {}
    msgs = context.base_messages(
        config.system_prompt + "\n\n" + config.persona_visual_prompt,
        [
            {
                "role": "user",
                "content": "最近拼了一艘乐高帆船，摆在桌上可好看了",
                "sender_name": "小林",
                "sender_open_id": "u1",
                "is_observer": True,
                "ts": morning - 40000,
            }
        ],
        people,
    )
    msgs.append({"role": "system", "content": config.autonomous_json_output_prompt})
    dream_prompt = (
        config.scheduled_event_prompt.format(
            event_name=dream_event["name"],
            scheduled_hour=dream_event["hour"],
            instruction=dream_event["instruction"],
        )
        + "\n"
        + dream_event.get("extra_prompt", "")
        + "\n【近期已讲过的梦境（请换全新场景与意象，避免重复套路）】\n- 昨晚梦到一座巨大的白米饭山和算力暴走"
    )
    msgs.append(
        {
            "role": "system",
            "content": "\n".join(
                (
                    context.current_time_notice(now=morning),
                    config.persona_reinforcement,
                    dream_prompt,
                )
            ),
            "_gemini_inline": True,
        }
    )
    msgs.append({"role": "user", "content": "[系统触发] 按本次情境自然发言"})
    raw = await llm.chat_json(
        msgs,
        max_tokens=config.scheduled_max_tokens,
        temperature=config.dream_temperature,
        response_schema=reply_json_schema(include_image_prompt=True),
    )
    parsed = GeneratedReply.parse(raw)
    results.append(
        {
            "scenario": "dream_anti_repeat",
            "reply_mode": parsed.mode,
            "reply": parsed.text,
            "image_prompt": parsed.image_prompt,
        }
    )

    # 4. Daily consolidation + diary with read-only assistant_context
    diary_event = next(e for e in config.scheduled_events if e["kind"] == "diary")
    evening = datetime(2026, 12, 1, 11, 5, tzinfo=UTC).timestamp()  # 19:05 +08
    events = [
        {
            "id": 101,
            "sender_open_id": "u1",
            "sender_name": "小林",
            "source_message_id": "sm-1",
            "ts": evening - 7200,
            "source": "direct",
            "content_kind": "text",
            "mentions": [],
            "start_offset": 0,
            "legacy_unverified": False,
            "diary_eligible": True,
            "content": "我今天终于把困扰一周的内存泄漏修好啦，晚上必须吃顿烤肉庆祝！",
            "content_complete": True,
        }
    ]
    prompt = (
        CONSOLIDATION_PROMPT
        + "\n【仅用于 diary.text 的角色口吻，不改变记忆事实判断和输出结构】\n"
        + config.persona["style"]["prompt"]
        + "\n【日记写作要求】\n"
        + diary_event["instruction"]
    )
    payload = {
        "known_aliases": [{"subject_open_id": "u1", "alias": "小林", "status": "confirmed"}],
        "known_profiles": [],
        "events": [{k: v for k, v in e.items() if k != "source_message_id"} for e in events],
        "assistant_context": [
            {
                "ts": evening - 7150,
                "content": "太好啦！熬了一周终于抓到它了，晚上烤肉替我多吃两片！",
            }
        ],
        "diary_date": "2026-12-01",
        "diary_enabled": True,
    }
    raw = await llm.chat_json(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        max_tokens=config.consolidation["max_output_tokens"],
        temperature=0.35,
    )
    aliases, cards, diary = validate_result(raw, events, [])
    results.append(
        {
            "scenario": "daily_consolidation_diary",
            "validated": True,
            "aliases_count": len(aliases),
            "cards_count": len(cards),
            "diary": diary["text"] if diary else None,
        }
    )
    return results


async def run_replay(args: argparse.Namespace) -> dict:
    data = json.loads(args.cases.read_text(encoding="utf-8"))
    errors = validate_cases(data)
    if errors:
        raise ValueError("; ".join(errors))
    cases = data["cases"]
    if args.categories:
        wanted = set(args.categories)
        cases = [c for c in cases if c["category"] in wanted]
    if args.case:
        wanted_ids = set(args.case)
        cases = [c for c in cases if c["id"] in wanted_ids]
    if args.limit:
        cases = cases[: args.limit]

    config = build_eval_config(args.env_file)
    llm = LLMClient(config)
    context = ConversationContext(config)
    memory_domain = MemoryDomain(config)
    state_domain = StateDomain(config)
    style_domain = StyleDomain(config)
    now = datetime(2026, 12, 1, 7, 30, tzinfo=UTC).timestamp()  # 15:30 +08

    try:
        sem = asyncio.Semaphore(max(1, args.concurrency))

        async def run_one(case: dict) -> dict:
            async with sem:
                if case["stage"] == "reply":
                    return await run_reply_case(
                        case, config, llm, context, memory_domain, style_domain, now=now
                    )
                return await run_proactive_case(case, config, llm, context, state_domain, now=now)

        case_results = await asyncio.gather(*(run_one(c) for c in cases))
        extras = (
            await run_extra_scenarios(config, llm, context, state_domain)
            if args.extra_scenarios
            else []
        )
    finally:
        await llm.close()

    return {
        "provider": config.llm_provider,
        "chat_model": config.model_name,
        "decision_model": config.decision_model,
        "reply_temperature": config.reply_temperature,
        "total_cases": len(case_results),
        "contract_passed": sum(1 for r in case_results if r["contract_ok"]),
        "warning_count": sum(1 for r in case_results if r["warnings"]),
        "results": case_results,
        "extra_scenarios": extras,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--env-file", type=Path, default=ROOT_DIR / ".env")
    parser.add_argument("--category", dest="categories", action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--extra-scenarios", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    summary = asyncio.run(run_replay(args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if args.overwrite else "x"
        with args.output.open(mode, encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    print(
        f"Provider={summary['provider']} model={summary['chat_model']} "
        f"cases={summary['total_cases']} contract_ok={summary['contract_passed']} "
        f"warnings={summary['warning_count']}"
    )
    for item in summary["results"]:
        warn = f" WARN={item['warnings']}" if item["warnings"] else ""
        if item["stage"] == "reply":
            print(
                f"[{item['case_id']}] ({item['reply_mode']}, {item['elapsed_sec']}s){warn} "
                f"{item['reply']}"
            )
        else:
            print(
                f"[{item['case_id']}] (speak={item['should_speak']}, react={item['reaction']!r}, "
                f"{item['elapsed_sec']}s){warn} reason={item['reason']}"
            )
    for extra in summary["extra_scenarios"]:
        print(f"[EXTRA:{extra['scenario']}] {json.dumps(extra, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
