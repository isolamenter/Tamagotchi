from __future__ import annotations

import math
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dafeiyu.domain.meme import MemeCatalog

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    feishu_app_id: str
    feishu_app_secret: str
    feishu_verification_token: str
    feishu_encrypt_key: str
    feishu_tenant_key: str
    feishu_asr_enabled: bool
    feishu_campaigns_enabled: bool
    house_url: str
    tts_model: str
    tts_voice: str
    tts_price_per_million_chars: float | None
    asr_price_per_minute: float | None
    voice_price_currency: str
    gm_token: str
    openai_base_url: str
    openai_api_key: str
    model_name: str
    long_term_model: str
    reflection: dict
    decision_model: str
    embed_model: str
    image_model: str
    llm_provider: str
    db_path: Path
    feishu_base: str

    prompts: dict
    persona: dict
    style_corpus: dict
    settings: dict
    style_retrieval: dict

    character_name: str
    character_icon: str
    memes_dir: Path
    meme_catalog: MemeCatalog

    persona_style_prompt: str
    persona_visual_prompt: str
    persona_style_reinforcement: str
    system_prompt: str
    direct_system_prompt: str
    persona_reinforcement: str
    user_wrap_template: str
    user_wrap_direct_template: str
    user_wrap_observer_template: str
    compress_prompt: str
    compress_user_line_template: str
    compress_assistant_line_template: str
    compress_user_message_template: str
    recall_header: str
    recall_card_template: str
    dialogue_decision_prompt: str
    json_output_prompt: str
    autonomous_json_output_prompt: str
    web_search_prompt: str
    proactive_eval_prompt: str
    proactive_review_prompt: str
    proactive_prompt: str
    scheduled_event_prompt: str
    fallback_replies: dict
    gm_default_speak_trigger: str

    consolidation: dict

    buffer_keep: int
    compress_threshold: int
    recall_scan_max: int
    recall_min_similarity: float
    reply_debounce_sec: float
    meme_review_timeout_sec: float
    observer_flush_max_count: int
    reply_max_tokens: int
    reply_temperature: float
    autonomous_temperature: float
    dream_temperature: float
    scheduled_max_tokens: int
    compress_max_tokens: int
    reply_timeout_sec: float
    web_search_enabled: bool
    web_search_context_size: str
    reply_reasoning_effort: str
    decision_reasoning_effort: str
    prompt_cache_retention: str

    tick_interval_sec: int
    followup_window_sec: float
    followup_debounce_sec: float
    followup_max_wait_sec: float
    followup_min_gap_sec: float
    followup_threshold: float
    followup_limit: int
    proactive_cooldown_sec: int
    unanswered_cooldown_sec: int
    proactive_min_gap_sec: float
    proactive_base_threshold: float
    proactive_high_threshold: float
    unanswered_eval_backoff_sec: float
    proactive_tz_offset_hours: float
    quiet_weekends: bool
    scheduled_events: tuple[dict, ...]
    scheduled_grace_sec: int
    proactive_min_new_msgs: int

    card_enabled: bool
    card_image_timeout_sec: int

    @property
    def daily_life_enabled(self) -> bool:
        return bool(
            self.reflection["daily_life"]
            and self.long_term_model
            and self.reflection["enabled"]
            and self.reflection["use_in_chat"]
            and self.consolidation["enabled"]
        )


def _load_toml(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_config(env: Mapping[str, str] | None = None) -> AppConfig:
    env = os.environ if env is None else env

    feishu_app_id = env["FEISHU_APP_ID"]
    feishu_app_secret = env["FEISHU_APP_SECRET"]
    feishu_verification_token = env["FEISHU_VERIFICATION_TOKEN"]
    feishu_encrypt_key = env.get("FEISHU_ENCRYPT_KEY", "")
    gm_token = env.get("GM_TOKEN", "")

    llm_provider = (env.get("LLM_PROVIDER", "openai") or "openai").strip().lower()
    if llm_provider != "openai":
        raise ValueError("Only 'openai' LLM_PROVIDER is supported")

    prompts = _load_toml(ROOT_DIR / "config" / "prompts.toml")
    persona = _load_toml(ROOT_DIR / "config" / "persona.toml")
    style_corpus = _load_toml(ROOT_DIR / "config" / "style_corpus.toml")
    settings = _load_toml(ROOT_DIR / "config" / "settings.toml")
    override = env.get("DAILY_LIFE_ENABLED", "").strip().lower()
    if override not in {"", "true", "false"}:
        raise ValueError("DAILY_LIFE_ENABLED must be true, false or empty")
    if override:
        settings["reflection"]["daily_life"] = override == "true"

    memory_config = settings.get("memory", {})
    reply_config = settings.get("reply", {})
    meme_config = settings["meme"]
    observer_config = settings.get("observer", {})
    llm_config = settings.get("llm", {})
    autonomous_config = settings.get("autonomous", {})
    card_config = settings.get("card", {})
    style_retrieval = settings.get("style_retrieval", {})

    persona_visual_prompt = persona["visual"]["prompt"].strip()
    visual_chat = (persona["visual"].get("chat_summary") or persona_visual_prompt).strip()
    persona_style_prompt = "\n\n".join((persona["style"]["prompt"].strip(), visual_chat))
    persona_style_reinforcement = persona["style"]["reinforcement"].strip()
    system = prompts["system"]
    system_prompt = system["template"].format(
        style_prompt=persona_style_prompt,
        speaker_guide=system["speakers"],
        address_label="已确认称呼",
    )
    direct_system_prompt = system["template"].format(
        style_prompt=persona_style_prompt,
        speaker_guide=system["direct_speakers"],
        address_label="可用称呼",
    )
    persona_reinforcement = prompts["persona_reinforcement"]["template"].format(
        style_reinforcement=persona_style_reinforcement
    )

    scheduled_events = tuple(prompts.get("scheduled_events", []))

    character_name = str(persona.get("style", {}).get("name", "大肥鱼")).strip() or "大肥鱼"
    character_icon = str(persona.get("style", {}).get("icon", "🐋")).strip() or "🐋"
    memes_dir = ROOT_DIR / "assets" / "memes"
    meme_catalog = MemeCatalog(_load_toml(ROOT_DIR / "config" / "meme_corpus.toml"), memes_dir)

    def flag(key: str) -> bool:
        value = env.get(key, "").strip().lower()
        if value not in {"", "true", "false"}:
            raise ValueError(f"{key} must be true, false or empty")
        return value == "true"

    def price(key: str) -> float | None:
        if not (raw := env.get(key, "").strip()):
            return None
        number = float(raw)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{key} must be a finite non-negative number")
        return number

    config = AppConfig(
        feishu_app_id=feishu_app_id,
        feishu_app_secret=feishu_app_secret,
        feishu_verification_token=feishu_verification_token,
        feishu_encrypt_key=feishu_encrypt_key,
        feishu_tenant_key=env.get("FEISHU_TENANT_KEY", "").strip(),
        feishu_asr_enabled=flag("FEISHU_ASR_ENABLED"),
        feishu_campaigns_enabled=flag("FEISHU_CAMPAIGNS_ENABLED"),
        house_url=env.get("HOUSE_URL", "").strip().rstrip("/"),
        tts_model=env.get("TTS_MODEL", "").strip(),
        tts_voice=env.get("TTS_VOICE", "").strip(),
        tts_price_per_million_chars=price("TTS_PRICE_PER_MILLION_CHARS"),
        asr_price_per_minute=price("ASR_PRICE_PER_MINUTE"),
        voice_price_currency=env.get("VOICE_PRICE_CURRENCY", "").strip().upper(),
        gm_token=gm_token,
        openai_base_url=env["OPENAI_BASE_URL"],
        openai_api_key=env["OPENAI_API_KEY"],
        model_name=env["CHAT_MODEL"],
        long_term_model=env.get("LONG_TERM_MODEL", "").strip(),
        reflection=settings["reflection"],
        decision_model=env["DECISION_MODEL"],
        embed_model=env["EMBED_MODEL"],
        image_model=env.get("IMAGE_MODEL", ""),
        llm_provider=llm_provider,
        db_path=Path(env.get("STATE_DB", str(ROOT_DIR / "dafeiyu.db"))),
        feishu_base="https://open.feishu.cn/open-apis",
        prompts=prompts,
        persona=persona,
        style_corpus=style_corpus,
        settings=settings,
        character_name=character_name,
        character_icon=character_icon,
        memes_dir=memes_dir,
        meme_catalog=meme_catalog,
        style_retrieval={
            "semantic_threshold": float(style_retrieval.get("semantic_threshold", 0.62)),
            "example_card_semantic_threshold": float(
                style_retrieval.get("example_card_semantic_threshold", 0.62)
            ),
            "second_semantic_threshold": float(
                style_retrieval.get("second_semantic_threshold", 0.68)
            ),
            "second_max_gap": float(style_retrieval.get("second_max_gap", 0.05)),
            "keyword_bonus": float(style_retrieval.get("keyword_bonus", 0.04)),
            "keyword_bonus_cap": float(style_retrieval.get("keyword_bonus_cap", 0.12)),
            "context_messages": int(style_retrieval.get("context_messages", 2)),
            "query_max_chars": int(style_retrieval.get("query_max_chars", 1500)),
            "embedding_batch_size": int(style_retrieval.get("embedding_batch_size", 50)),
            "init_timeout_sec": float(style_retrieval.get("init_timeout_sec", 30.0)),
        },
        persona_style_prompt=persona_style_prompt,
        persona_visual_prompt=persona_visual_prompt,
        persona_style_reinforcement=persona_style_reinforcement,
        system_prompt=system_prompt,
        direct_system_prompt=direct_system_prompt,
        persona_reinforcement=persona_reinforcement,
        user_wrap_template=prompts["user_wrap"]["template"],
        user_wrap_direct_template=prompts["user_wrap"]["direct_template"],
        user_wrap_observer_template=prompts["user_wrap"]["observer_template"],
        compress_prompt=prompts["compress"]["prompt"],
        compress_user_line_template=prompts["compress"]["user_line_template"],
        compress_assistant_line_template=prompts["compress"]["assistant_line_template"].replace(
            "{character_name}", character_name
        ),
        compress_user_message_template=prompts["compress"]["user_message_template"],
        recall_header=prompts["recall"]["header"],
        recall_card_template=prompts["recall"]["card_template"],
        dialogue_decision_prompt=prompts["dialogue_decision"]["prompt"],
        json_output_prompt=prompts["json_output"]["prompt"],
        autonomous_json_output_prompt=prompts["json_output"]["autonomous_prompt"],
        web_search_prompt=prompts["web_search"]["prompt"],
        proactive_review_prompt=prompts["proactive_eval"]["review_prompt"],
        proactive_eval_prompt=prompts.get("proactive_eval", {}).get("prompt", ""),
        proactive_prompt=prompts["proactive"]["prompt"],
        scheduled_event_prompt=prompts["scheduled_event"]["prompt"],
        fallback_replies=prompts["fallback_reply"],
        gm_default_speak_trigger=prompts["gm"]["default_speak_trigger"],
        consolidation={
            "enabled": bool(settings.get("consolidation", {}).get("enabled", True)),
            "hour": int(settings.get("consolidation", {}).get("hour", 19)),
            "max_messages": int(settings.get("consolidation", {}).get("max_messages", 300)),
            "max_context_chars": int(
                settings.get("consolidation", {}).get("max_context_chars", 64000)
            ),
            "max_output_tokens": int(
                settings.get("consolidation", {}).get("max_output_tokens", 6000)
            ),
            "max_calls_per_day": int(settings.get("consolidation", {}).get("max_calls_per_day", 4)),
            "initial_lookback_days": int(
                settings.get("consolidation", {}).get("initial_lookback_days", 0)
            ),
            "retry_sec": float(settings.get("consolidation", {}).get("retry_sec", 900)),
            "timeout_sec": float(settings.get("consolidation", {}).get("timeout_sec", 90)),
        },
        buffer_keep=int(memory_config.get("buffer_keep", 80)),
        compress_threshold=int(memory_config.get("compress_threshold", 200)),
        recall_scan_max=int(memory_config.get("recall_scan_max", 2000)),
        recall_min_similarity=float(memory_config.get("recall_min_similarity", 0.35)),
        reply_debounce_sec=float(reply_config.get("debounce_sec", 1.5)),
        meme_review_timeout_sec=float(meme_config["review_timeout_sec"]),
        observer_flush_max_count=int(observer_config.get("flush_max_count", 50)),
        reply_max_tokens=int(llm_config.get("reply_max_tokens", 1200)),
        reply_temperature=float(llm_config.get("reply_temperature", 0.75)),
        autonomous_temperature=float(llm_config.get("autonomous_temperature", 0.7)),
        dream_temperature=float(llm_config.get("dream_temperature", 0.9)),
        scheduled_max_tokens=int(llm_config.get("scheduled_max_tokens", 1000)),
        compress_max_tokens=int(llm_config.get("compress_max_tokens", 2000)),
        reply_timeout_sec=float(llm_config.get("reply_timeout_sec", 60)),
        web_search_enabled=bool(llm_config.get("web_search_enabled", True)),
        web_search_context_size=str(llm_config.get("web_search_context_size", "low"))
        .strip()
        .lower(),
        reply_reasoning_effort=str(llm_config.get("reply_reasoning_effort", "")).strip().lower(),
        decision_reasoning_effort=str(llm_config.get("decision_reasoning_effort", ""))
        .strip()
        .lower(),
        prompt_cache_retention=str(llm_config.get("prompt_cache_retention", "")).strip().lower(),
        followup_window_sec=float(autonomous_config["followup_window_sec"]),
        followup_debounce_sec=float(autonomous_config["followup_debounce_sec"]),
        followup_max_wait_sec=float(autonomous_config["followup_max_wait_sec"]),
        followup_min_gap_sec=float(autonomous_config["followup_min_gap_sec"]),
        followup_threshold=float(autonomous_config["followup_threshold"]),
        followup_limit=int(autonomous_config["followup_limit"]),
        tick_interval_sec=int(autonomous_config.get("tick_interval_sec", 60)),
        proactive_cooldown_sec=int(autonomous_config.get("cooldown_sec", 600)),
        unanswered_cooldown_sec=int(autonomous_config.get("unanswered_cooldown_sec", 1800)),
        proactive_min_gap_sec=float(autonomous_config.get("min_interject_gap_sec", 30.0)),
        proactive_base_threshold=float(autonomous_config.get("base_threshold", 0.55)),
        proactive_high_threshold=float(autonomous_config.get("high_threshold", 0.85)),
        unanswered_eval_backoff_sec=float(
            autonomous_config.get("unanswered_eval_backoff_sec", 300.0)
        ),
        proactive_tz_offset_hours=float(autonomous_config.get("timezone_offset_hours", 8.0)),
        quiet_weekends=bool(autonomous_config.get("quiet_weekends", False)),
        scheduled_events=tuple(scheduled_events),
        scheduled_grace_sec=int(autonomous_config.get("scheduled_grace_sec", 3600)),
        proactive_min_new_msgs=int(autonomous_config.get("proactive_min_new_msgs", 1)),
        card_enabled=bool(card_config.get("enabled", True)),
        card_image_timeout_sec=int(card_config.get("image_timeout_sec", 120)),
    )

    required = {
        "FEISHU_APP_ID": config.feishu_app_id,
        "FEISHU_APP_SECRET": config.feishu_app_secret,
        "FEISHU_VERIFICATION_TOKEN": config.feishu_verification_token,
        "OPENAI_BASE_URL": config.openai_base_url,
        "OPENAI_API_KEY": config.openai_api_key,
        "CHAT_MODEL": config.model_name,
        "DECISION_MODEL": config.decision_model,
        "EMBED_MODEL": config.embed_model,
    }
    missing = [key for key, value in required.items() if not value.strip()]
    if missing:
        raise ValueError("Missing configuration: " + ", ".join(missing))
    if not config.voice_price_currency and (
        config.tts_price_per_million_chars is not None or config.asr_price_per_minute is not None
    ):
        raise ValueError("VOICE_PRICE_CURRENCY is required when a voice price is configured")
    if (config.feishu_campaigns_enabled or config.house_url) and not config.feishu_tenant_key:
        raise ValueError("FEISHU_TENANT_KEY is required for campaigns and house")
    if config.house_url:
        from urllib.parse import urlsplit

        url = urlsplit(config.house_url)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.path
            or url.query
            or url.fragment
        ):
            raise ValueError("HOUSE_URL must be an HTTPS origin")
    if not 0 <= config.buffer_keep < config.compress_threshold:
        raise ValueError("memory.buffer_keep must be below compress_threshold")
    if any(
        value <= 0
        for value in (
            config.tick_interval_sec,
            config.reply_max_tokens,
            config.scheduled_max_tokens,
            config.observer_flush_max_count,
            config.recall_scan_max,
        )
    ):
        raise ValueError("Intervals, limits and token budgets must be positive")
    if not (
        0
        <= config.followup_debounce_sec
        <= config.followup_max_wait_sec
        <= config.followup_window_sec
        <= 3600
        and 0 < config.followup_min_gap_sec <= config.followup_window_sec
        and 0 < config.followup_threshold <= 1
        and config.followup_limit > 0
    ):
        raise ValueError("invalid autonomous followup settings")
    if config.reply_debounce_sec < 0 or config.proactive_min_gap_sec < 0:
        raise ValueError("Debounce and interject gap cannot be negative")
    if not (0.0 <= config.proactive_base_threshold <= config.proactive_high_threshold <= 1.0):
        raise ValueError("autonomous thresholds must satisfy 0 <= base <= high <= 1")
    if config.unanswered_eval_backoff_sec < 0:
        raise ValueError("autonomous.unanswered_eval_backoff_sec cannot be negative")
    if not 0 < config.reply_timeout_sec <= 120:
        raise ValueError("llm.reply_timeout_sec must be in (0, 120]")
    if config.web_search_context_size not in {"low", "medium", "high"}:
        raise ValueError("llm.web_search_context_size must be low, medium, or high")
    valid_efforts = {"", "none", "minimal", "low", "medium", "high", "xhigh"}
    if (
        config.reply_reasoning_effort not in valid_efforts
        or config.decision_reasoning_effort not in valid_efforts
    ):
        raise ValueError("Invalid llm reasoning effort")
    if config.prompt_cache_retention not in {"", "in_memory", "24h"}:
        raise ValueError("llm.prompt_cache_retention must be '', 'in_memory', or '24h'")
    if not 0 < config.meme_review_timeout_sec <= 60:
        raise ValueError("meme.review_timeout_sec must be in (0, 60]")
    if not all(0 <= event["hour"] < 24 for event in config.scheduled_events):
        raise ValueError("Scheduled hours must be between 0 and 23")
    if any(event["kind"] not in {"dream", "diary"} for event in config.scheduled_events):
        raise ValueError("Unknown scheduled event")
    if (
        not 0 <= config.consolidation["hour"] < 24
        or not 16000 <= config.consolidation["max_context_chars"] <= 500000
        or config.consolidation["initial_lookback_days"] < 0
        or any(
            config.consolidation[k] <= 0
            for k in (
                "max_messages",
                "max_output_tokens",
                "max_calls_per_day",
                "retry_sec",
                "timeout_sec",
            )
        )
    ):
        raise ValueError("Invalid consolidation bounds")
    if not 0 < float(memory_config.get("identity_resolve_timeout_sec", 8)) <= 30:
        raise ValueError("Identity routing timeout must be in (0,30]")
    if not 0 < float(autonomous_config.get("fresh_activity_sec", 180)) <= 3600:
        raise ValueError("Fresh activity window must be in (0,3600]")
    if not 0 < float(autonomous_config["scheduled_generation_timeout_sec"]) <= 300:
        raise ValueError("Invalid scheduled timeout")
    ref = config.reflection
    if (
        any(type(ref[k]) is not bool for k in ("enabled", "use_in_chat", "daily_life"))
        or any(
            type(ref[k]) is not int
            for k in ("hour", "max_context_chars", "max_output_tokens", "max_calls_per_day")
        )
        or not 0 <= ref["hour"] < 24
        or not 16000 <= ref["max_context_chars"] <= 500000
        or not 1 <= ref["max_calls_per_day"] <= 100
        or not 1 <= ref["max_output_tokens"] <= 64000
        or any(not 0 < ref[k] <= 86400 for k in ("timeout_sec", "retry_sec"))
    ):
        raise ValueError("Invalid reflection settings")
    if config.daily_life_enabled and ref["hour"] != config.consolidation["hour"]:
        raise ValueError("daily_life requires matching reflection and consolidation hours")
    return config
