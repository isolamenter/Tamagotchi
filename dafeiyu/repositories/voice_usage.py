"""Daily per-group voice request totals. No text, audio, file keys or member identifiers."""

import json
import logging
import time
from contextlib import asynccontextmanager

from dafeiyu.repositories.feishu_records import identifier
from dafeiyu.repositories.sqlite import run_io
from dafeiyu.repositories.visibility import put, value

log = logging.getLogger("dafeiyu")


def _day(config, ts):
    return time.strftime("%Y-%m-%d", time.gmtime(ts + 3600 * config.proactive_tz_offset_hours))


@asynccontextmanager
async def measure_voice(db, config, cid, kind, *, chars=0, duration_ms=0):
    """Measure actual provider calls, including failures; a cache hit is not a call."""
    ts, start = time.time(), time.monotonic()
    usage = {"success": False, "duration_ms": duration_ms}
    try:
        yield usage
    finally:
        elapsed_ms = round((time.monotonic() - start) * 1000)
        tts = kind == "tts"
        rate = config.tts_price_per_million_chars if tts else config.asr_price_per_minute
        model = config.tts_model if tts else "16k_auto"
        currency = config.voice_price_currency if rate is not None else None
        # Rate changes within a day must not re-price earlier requests.
        prefix = f"voice_usage:{cid}:"
        day = _day(config, ts)
        key = f"{prefix}{day}:" + identifier(kind, model, rate, currency)

        def save():
            with db.connect() as conn:
                conn.execute("PRAGMA busy_timeout=200")
                conn.execute("BEGIN IMMEDIATE")
                row = json.loads(value(conn, key, "{}")) or dict(
                    date=day,
                    kind=kind,
                    model=model,
                    currency=currency,
                    unit_price=rate,
                    price_unit="million_chars" if tts else "minute",
                    attempts=0,
                    succeeded=0,
                    input_chars=0,
                    duration_ms=0,
                    total_elapsed_ms=0,
                )
                row["attempts"] += 1
                row["succeeded"] += int(usage["success"])
                row["total_elapsed_ms"] += elapsed_ms
                row["duration_ms"] += usage["duration_ms"]
                row["input_chars"] += chars
                put(conn, key, row)
                if row["attempts"] == 1:
                    conn.execute(
                        "DELETE FROM sys_cache WHERE key GLOB ? AND key<?",
                        (prefix + "*", prefix + _day(config, ts - 89 * 86400)),
                    )

        try:
            await run_io(save)
        except Exception as exc:
            # Metrics cannot convert a completed synthesis into another paid attempt.
            log.warning("voice usage unavailable: %s", type(exc).__name__)


async def usage_for_group(db, config, cid, days):
    if not 1 <= days <= 90:
        raise ValueError("usage range must be between 1 and 90 days")
    prefix = f"voice_usage:{cid}:"
    earliest = _day(config, time.time() - (days - 1) * 86400)

    def read():
        result = []
        with db.connect() as conn:
            for (raw,) in conn.execute(
                "SELECT val FROM sys_cache WHERE key GLOB ? AND key>=? ORDER BY key DESC",
                (prefix + "*", prefix + earliest),
            ):
                row = json.loads(raw)
                units = (
                    row["input_chars"] / 1_000_000
                    if row["kind"] == "tts"
                    else row["duration_ms"] / 60_000
                )
                rate = row["unit_price"]
                row["estimated_cost"] = round(rate * units, 12) if rate is not None else None
                result.append(row)
        return result

    return await run_io(read)
