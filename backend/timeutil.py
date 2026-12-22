"""UTC and business-timezone time helpers compatible with naive-UTC database columns."""
import os
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def utcnow_naive() -> datetime:
    """Return current UTC time as a naive datetime without deprecated utcnow()."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _system_iana_timezone() -> Optional[tzinfo]:
    """Best-effort resolution of an IANA ZoneInfo from env or POSIX host config."""
    for env_key in ("APP_TIMEZONE", "TZ"):
        raw = (os.getenv(env_key) or "").strip()
        if not raw:
            continue
        candidate = raw[1:] if raw.startswith(":") else raw
        try:
            return ZoneInfo(candidate)
        except (ZoneInfoNotFoundError, KeyError, ValueError):
            continue

    tz_file = Path("/etc/timezone")
    if tz_file.is_file():
        try:
            name = tz_file.read_text(encoding="utf-8").strip()
            if name:
                return ZoneInfo(name)
        except (OSError, ZoneInfoNotFoundError, KeyError, ValueError):
            pass

    localtime = Path("/etc/localtime")
    try:
        if localtime.is_symlink():
            resolved = str(localtime.resolve())
            marker = "/zoneinfo/"
            idx = resolved.find(marker)
            if idx != -1:
                return ZoneInfo(resolved[idx + len(marker):])
    except (OSError, ZoneInfoNotFoundError, KeyError, ValueError):
        pass
    return None


def resolve_timezone(tz: Optional[tzinfo] = None) -> Optional[tzinfo]:
    """Return explicit tz, or a DST-aware ZoneInfo when available; None means OS per-timestamp local."""
    if tz is not None:
        return tz
    return _system_iana_timezone()


def local_now(tz: Optional[tzinfo] = None) -> datetime:
    """Return current aware datetime in the business/local timezone (DST-aware when ZoneInfo exists)."""
    target_tz = resolve_timezone(tz)
    if target_tz is not None:
        return datetime.now(target_tz)
    return datetime.now().astimezone()


def utc_to_local(value: datetime, tz: Optional[tzinfo] = None) -> datetime:
    """Convert a naive-UTC or aware datetime into the target/local timezone without freezing DST offsets."""
    aware = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    target_tz = resolve_timezone(tz)
    if target_tz is not None:
        return aware.astimezone(target_tz)
    return aware.astimezone()


def local_day_utc_bounds(day: date, tz: Optional[tzinfo] = None) -> tuple[datetime, datetime]:
    """Return half-open naive-UTC bounds [utc_start, utc_end) for a local calendar day.

    Computes both midnights independently so 23-hour (spring-forward) and
    25-hour (fall-back) DST transition days have exact UTC boundaries.
    """
    next_day = day + timedelta(days=1)
    target_tz = resolve_timezone(tz)
    if target_tz is not None:
        day_start = datetime(day.year, day.month, day.day, tzinfo=target_tz)
        day_end = datetime(next_day.year, next_day.month, next_day.day, tzinfo=target_tz)
    else:
        day_start = datetime(day.year, day.month, day.day).astimezone()
        day_end = datetime(next_day.year, next_day.month, next_day.day).astimezone()
    return (
        day_start.astimezone(timezone.utc).replace(tzinfo=None),
        day_end.astimezone(timezone.utc).replace(tzinfo=None),
    )
