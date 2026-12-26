"""专注统计按业务自然日归属。focus 存本地时间，待办 pomodoro 存 UTC。"""
from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import and_, case, func, or_
from sqlalchemy.orm import Session

from . import models
from .timeutil import local_day_utc_bounds, resolve_timezone

FOCUS_KINDS = ("focus", "pomodoro")


def _since(day: date):
    fs = models.FocusSession
    utc_start, _ = local_day_utc_bounds(day)
    return or_(
        and_(fs.kind == "focus", fs.started_at >= datetime.combine(day, time.min)),
        and_(fs.kind == "pomodoro", fs.started_at >= utc_start),
    )


def _local_cutoff(now: datetime) -> datetime:
    """无偏移的历史时间按第一次出现解释，回拨后第一次 01:50 仍早于第二次 01:10。"""
    if not now.fold:
        return now.replace(tzinfo=None)
    # 两次同名时刻之间恰有一次回拨。找到回拨前最后一个本地时间，
    # 避免简单加一小时把 02:00 之后的记录也算进来，兼容半小时回拨。
    left = now.replace(fold=0).astimezone(timezone.utc)
    right = now.astimezone(timezone.utc)
    while right - left > timedelta.resolution:
        mid = left + (right - left) // 2
        if mid.astimezone(now.tzinfo).fold:
            right = mid
        else:
            left = mid
    return left.astimezone(now.tzinfo).replace(tzinfo=None)


def _completed_through(now: datetime):
    fs = models.FocusSession
    local_end = _local_cutoff(now)
    utc_end = now.astimezone(timezone.utc).replace(tzinfo=None)

    def through(kind, cutoff):
        return and_(fs.kind == kind, fs.started_at <= cutoff,
                    or_(fs.ended_at.is_(None), fs.ended_at <= cutoff))

    return and_(
        fs.completed.is_(True),
        or_(through("focus", local_end), through("pomodoro", utc_end)),
    )


def focus_totals(db: Session, now: datetime, monday: date, month_start: date):
    """在同一快照内汇总完成次数、累计分钟、本周分钟和本月分钟。"""
    fs = models.FocusSession
    row = db.query(
        func.count(fs.id),
        func.sum(fs.actual_minutes),
        func.sum(case((_since(monday), fs.actual_minutes), else_=0)),
        func.sum(case((_since(month_start), fs.actual_minutes), else_=0)),
    ).filter(_completed_through(now)).one()
    return tuple(int(value or 0) for value in row)


def focus_calendar(db: Session, start: date, now: datetime) -> tuple[dict[date, int], int]:
    """一次流式读取热力图区间，复用同一份数据计算今日、周和月统计。"""
    fs = models.FocusSession
    rows = db.query(fs.kind, fs.started_at, fs.actual_minutes).filter(
        _completed_through(now), _since(start)
    ).yield_per(512)
    zone = resolve_timezone()
    today = now.date()
    minutes_by_day = {}
    count = 0
    for kind, started_at, minutes in rows:
        if kind == "pomodoro":
            started_at = started_at.replace(tzinfo=timezone.utc).astimezone(zone)
        day = started_at.date()
        minutes_by_day[day] = minutes_by_day.get(day, 0) + int(minutes or 0)
        if day == today:
            count += 1
    return minutes_by_day, count
