"""艾宾浩斯遗忘曲线与可选 SM-2：复习阶段推进与间隔计算。

阶段约定（与 app.py 一致）：
- 默认固定艾宾浩斯模式（schedule_mode='ebbinghaus'）：
  - stage 从 1 开始；steps 为间隔天数列表（默认 "1,2,4,7,15,30,60"）。
  - stage > len(steps) 视为「已掌握」（mark_mastered 将 stage 置为 len(steps)+1）。
  - 答错（remembered=False）回到第 1 阶段（重置记忆曲线）。
- 可选 SM-2 模式（schedule_mode='sm2'）：
  - 按评分 quality（0–5；仅传 remembered 时 True→4、False→1）动态调整
    ease_factor（下限 1.3）与下一次间隔天数（1 → 6 → round(prev * EF)）。
"""
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from .timeutil import utcnow_naive

_DEFAULT_STEPS = [1, 2, 4, 7, 15, 30, 60]
MAX_REVIEW_DAYS = 36500
MAX_REVIEW_STAGES = 100
DEFAULT_EASE_FACTOR = 2.5
MIN_EASE_FACTOR = 1.3
SM2_INITIAL_INTERVAL_DAYS = 1
VALID_SCHEDULE_MODES = ("ebbinghaus", "sm2")


def normalize_schedule_mode(mode: Optional[str]) -> str:
    """标准化调度模式；未知或空值安全回退到默认固定艾宾浩斯。"""
    normalized = (mode or "").strip().lower()
    return normalized if normalized in VALID_SCHEDULE_MODES else "ebbinghaus"


def get_steps(s: str) -> List[int]:
    """解析 '1,2,4,7,15,30,60' 为间隔天数列表；空或非法时回退默认。"""
    if not s or not s.strip():
        return list(_DEFAULT_STEPS)
    try:
        steps = [int(p.strip()) for p in s.split(",")]
        if (not steps or len(steps) > MAX_REVIEW_STAGES
                or any(day < 1 or day > MAX_REVIEW_DAYS for day in steps)
                or any(a >= b for a, b in zip(steps, steps[1:]))):
            return list(_DEFAULT_STEPS)
        return steps
    except (ValueError, TypeError, AttributeError):
        return list(_DEFAULT_STEPS)


def next_review_for_stage(stage: int, steps: List[int], base: datetime = None) -> datetime:
    """根据当前阶段返回下次复习时间（base + 间隔天数）。"""
    if base is None:
        base = utcnow_naive()
    if not steps:
        return base + timedelta(days=1)
    idx = min(max(int(stage), 1) - 1, len(steps) - 1)
    return base + timedelta(days=steps[idx])


def next_review_after_days(days: int, base: datetime = None) -> datetime:
    """按给定天数返回下次复习时间（用于 SM-2 动态间隔）。"""
    if base is None:
        base = utcnow_naive()
    clamped = max(1, min(int(days), MAX_REVIEW_DAYS))
    return base + timedelta(days=clamped)


def initial_review_at(
    schedule_mode: Optional[str],
    steps: List[int],
    base: datetime = None,
) -> datetime:
    """统一的首次建计划与重新学习到期时间策略。

    SM-2 使用独立的初始间隔（SM2_INITIAL_INTERVAL_DAYS），不受固定艾宾浩斯
    ebbinghaus_steps 首间隔影响；固定艾宾浩斯模式使用 steps[0]。
    """
    if normalize_schedule_mode(schedule_mode) == "sm2":
        return next_review_after_days(SM2_INITIAL_INTERVAL_DAYS, base=base)
    return next_review_for_stage(1, steps, base=base)


def sm2_next(
    repetitions: int,
    interval_days: int,
    ease_factor: float,
    quality: int,
) -> Tuple[int, int, float]:
    """标准 SM-2 算法，返回 (新连胜次数 repetitions, 新间隔天数, 新易度因子 EF)。"""
    q = max(0, min(int(quality), 5))
    ef = float(ease_factor) if ease_factor is not None else DEFAULT_EASE_FACTOR
    if ef < MIN_EASE_FACTOR:
        ef = MIN_EASE_FACTOR
    new_ef = round(max(MIN_EASE_FACTOR, ef + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))), 4)
    reps = max(0, int(repetitions or 0))
    prev_interval = max(0, int(interval_days or 0))
    if q < 3:
        return 0, 1, new_ef
    new_reps = reps + 1
    if new_reps == 1:
        new_interval = 1
    elif new_reps == 2:
        new_interval = 6
    else:
        new_interval = min(MAX_REVIEW_DAYS, max(1, round(max(1, prev_interval) * new_ef)))
    return new_reps, new_interval, new_ef


def advance_stage(stage: int, remembered: bool, steps: List[int]) -> int:
    """复习反馈推进阶段：记住→下一阶段；答错→重置到第 1 阶段。"""
    n = len(steps)
    if remembered:
        return min(int(stage) + 1, n + 1)
    return 1


def is_mastered(stage: int, steps: List[int]) -> bool:
    """是否已掌握：阶段超过最后一步。"""
    return int(stage) > len(steps)
