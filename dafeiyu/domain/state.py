from __future__ import annotations

import time

from dafeiyu.config import AppConfig


class StateDomain:
    def __init__(self, config: AppConfig):
        self.config = config

    def initial_state(self) -> dict:
        return {
            "last_update_ts": time.time(),
            "last_social_ts": 0.0,
            "last_reply_ts": 0.0,
            "last_proactive_ts": 0.0,
            "last_dream_date": "",
            "last_diary_date": "",
            "last_proactive_topic": "",
            "last_proactive_answered": True,
        }

    def normalize_state(self, stored: dict | None) -> dict:
        """Only conversation scheduling fields belong in runtime state."""
        raw = stored or {}
        base = self.initial_state()
        base.update({key: value for key, value in raw.items() if key in base})
        for key in (
            "last_update_ts",
            "last_social_ts",
            "last_proactive_ts",
            "last_reply_ts",
        ):
            try:
                base[key] = float(base.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                base[key] = 0.0
        return base

    def local_time(self, now_ts: float) -> time.struct_time:
        return time.gmtime(now_ts + self.config.proactive_tz_offset_hours * 3600)

    def format_local_clock(self, now_ts: float) -> str:
        local = self.local_time(now_ts)
        weekday = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[local.tm_wday]
        return time.strftime(f"%Y-%m-%d {weekday} %H:%M", local)

    def format_relative_age(self, ts: float, now_ts: float) -> str:
        if not ts or ts <= 0:
            return ""
        delta = max(0.0, now_ts - ts)
        now_local = self.local_time(now_ts)
        ts_local = self.local_time(ts)
        now_day = int((now_ts + self.config.proactive_tz_offset_hours * 3600) // 86400)
        ts_day = int((ts + self.config.proactive_tz_offset_hours * 3600) // 86400)
        day_diff = now_day - ts_day
        if day_diff <= 0:
            if delta < 3600:
                return "刚才"
            return "今天"
        if day_diff == 1:
            return "昨天"
        if day_diff == 2:
            return "前天"
        if day_diff <= 14:
            return f"{day_diff}天前"
        if ts_local.tm_year == now_local.tm_year:
            return f"{ts_local.tm_mon}月{ts_local.tm_mday}日"
        return time.strftime("%Y-%m-%d", ts_local)

    def format_time_gap(self, delta_sec: float) -> str:
        if delta_sec < 1800:
            return ""
        if delta_sec < 3600:
            return f"{int(delta_sec // 60)}分钟前"
        if delta_sec < 86400:
            return f"{int(delta_sec // 3600)}小时前"
        return f"{int(delta_sec // 86400)}天前"

    def local_date_hour(self, now_ts: float) -> tuple[str, int]:
        local = self.local_time(now_ts)
        return time.strftime("%Y-%m-%d", local), local.tm_hour

    def local_hour(self, now_ts: float) -> int:
        return self.local_date_hour(now_ts)[1]

    def is_weekend_rest(self, now_ts: float) -> bool:
        return self.config.quiet_weekends and self.local_time(now_ts).tm_wday >= 5

    def public_state(self, state: dict) -> dict:
        return {
            "last_update_ts": state.get("last_update_ts"),
            "last_proactive_ts": state.get("last_proactive_ts"),
            "last_reply_ts": state.get("last_reply_ts"),
            "last_dream_date": state.get("last_dream_date", ""),
            "last_diary_date": state.get("last_diary_date", ""),
            "last_proactive_topic": state.get("last_proactive_topic", ""),
            "last_proactive_answered": state.get("last_proactive_answered", True),
        }
