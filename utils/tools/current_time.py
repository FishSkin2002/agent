from datetime import datetime, timedelta, timezone as fixed_timezone


CURRENT_TIME = "get_current_time"
TIMEZONES = {
    "UTC": fixed_timezone.utc,
    "Asia/Shanghai": fixed_timezone(timedelta(hours=8)),
}
CURRENT_TIME_TOOL = {
    "type": "function",
    "function": {
        "name": CURRENT_TIME,
        "description": "读取当前时刻。需要确定今天、最近一周等日期边界时使用。",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string", "enum": list(TIMEZONES)}},
            "additionalProperties": False,
        },
    },
}


def utc_now() -> datetime:
    return datetime.now(fixed_timezone.utc)


def get_current_time(timezone: str = "Asia/Shanghai") -> dict[str, str]:
    """Return the clock instant with a fixed, explicitly supported offset."""
    if not isinstance(timezone, str) or timezone not in TIMEZONES:
        raise ValueError("timezone 仅支持 UTC 和 Asia/Shanghai。")
    now = utc_now().replace(microsecond=0)
    return {
        "utc": now.isoformat(),
        "local": now.astimezone(TIMEZONES[timezone]).isoformat(),
        "timezone": timezone,
    }
