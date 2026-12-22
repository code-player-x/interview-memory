"""作答与后台重试共用的错题、复习状态与活动统计写入；调用方负责事务。"""
from datetime import date, datetime
from typing import Optional
from sqlalchemy import case, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from . import models
from .ebbinghaus import (
    DEFAULT_EASE_FACTOR, MIN_EASE_FACTOR, get_steps, initial_review_at, normalize_schedule_mode,
)
from .timeutil import local_day_utc_bounds, local_now, utc_to_local


def _update_wrong_book(db: Session, question_id: int, user_answer: str, error_reason: str, now: datetime):
    """原子创建或更新错题本；唯一索引和 savepoint 覆盖首写竞争。"""
    values = {
        # 历史 NULL 表示至少已经记录过一次，不应在下一次答错时退回为 1。
        "wrong_count": func.coalesce(models.WrongBook.wrong_count, 1) + 1,
        "last_user_answer": user_answer,
        "error_reason": error_reason or models.WrongBook.error_reason,
        "mastery": "reviewing",
        "updated_at": now,
        "first_wrong_at": func.coalesce(models.WrongBook.first_wrong_at, now),
    }
    updated = (db.query(models.WrongBook)
               .filter(models.WrongBook.question_id == question_id)
               .update(values, synchronize_session=False))
    if updated:
        return

    try:
        with db.begin_nested():
            db.add(models.WrongBook(
                question_id=question_id,
                first_wrong_at=now,
                wrong_count=1,
                last_user_answer=user_answer,
                error_reason=error_reason or "",
                mastery="learning",
                updated_at=now,
            ))
            db.flush()
    except IntegrityError:
        # 另一个请求刚好插入同题行，保持其首错时间并给它原子加一。
        (db.query(models.WrongBook)
           .filter(models.WrongBook.question_id == question_id)
           .update(values, synchronize_session=False))


def _ensure_review_schedule(db: Session, question_id: int, now: datetime):
    """首次答错建计划；已掌握或已推进的待复习计划再答错时重置回初始阶段，保留累计复习次数。"""
    existing = (db.query(models.ReviewSchedule)
                .filter(models.ReviewSchedule.question_id == question_id)
                .first())
    # 这里不能调用会 commit 的 get_settings，作答的全部副作用必须保持同事务。
    setting = db.query(models.Settings.ebbinghaus_steps, models.Settings.schedule_mode).first()
    steps = get_steps(setting[0] if setting else "")
    mode = normalize_schedule_mode(setting[1] if setting else None)
    target_next_at = initial_review_at(mode, steps, base=now)
    if existing and existing.status != "done":
        row_mode = normalize_schedule_mode(existing.schedule_mode)
        needs_reset = (
            (existing.stage or 1) > 1
            or (existing.sm2_repetitions or 0) > 0
            or (existing.interval_days or 0) > 0
            or row_mode != mode
            or (existing.next_review_at is not None and existing.next_review_at > target_next_at)
        )
        if not needs_reset:
            return
        next_at = (
            min(existing.next_review_at, target_next_at)
            if existing.next_review_at is not None
            else target_next_at
        )
        if row_mode == mode and existing.ease_factor is not None and existing.ease_factor >= MIN_EASE_FACTOR:
            ease_factor = existing.ease_factor
        else:
            ease_factor = DEFAULT_EASE_FACTOR
        (db.query(models.ReviewSchedule)
           .filter(models.ReviewSchedule.question_id == question_id,
                   func.coalesce(models.ReviewSchedule.status, "pending") != "done")
           .update({
               "stage": 1,
               "status": "pending",
               "next_review_at": next_at,
               "interval_days": 0,
               "sm2_repetitions": 0,
               "schedule_mode": mode,
               "ease_factor": ease_factor,
               "version": func.coalesce(models.ReviewSchedule.version, 0) + 1,
           }, synchronize_session=False))
        return
    if existing:
        (db.query(models.ReviewSchedule)
           .filter(models.ReviewSchedule.question_id == question_id,
                   models.ReviewSchedule.status == "done")
           .update({
               "stage": 1, "status": "pending", "next_review_at": target_next_at,
               "interval_days": 0, "sm2_repetitions": 0, "schedule_mode": mode,
               "ease_factor": DEFAULT_EASE_FACTOR,
               "version": func.coalesce(models.ReviewSchedule.version, 0) + 1,
           }, synchronize_session=False))
        return
    try:
        with db.begin_nested():
            db.add(models.ReviewSchedule(
                question_id=question_id,
                stage=1,
                next_review_at=target_next_at,
                review_count=0,
                status="pending",
                ease_factor=DEFAULT_EASE_FACTOR,
                interval_days=0,
                schedule_mode=mode,
                sm2_repetitions=0,
                version=0,
            ))
            db.flush()
    except IntegrityError:
        # 竞争者已成功创建，无需覆盖已有的阶段或下次复习时间。
        pass


def _aggregate_submissions_for_day(db: Session, day: date, *, tz=None) -> tuple[int, int, int]:
    """在当前事务内按本地自然日 UTC 边界聚合 submissions。"""
    utc_start, utc_end = local_day_utc_bounds(day, tz=tz)
    answered_cnt, correct_cnt, wrong_cnt = db.query(
        func.count(models.Submission.id),
        func.coalesce(func.sum(case((models.Submission.is_correct.is_(True), 1), else_=0)), 0),
        func.coalesce(func.sum(case((models.Submission.is_correct.is_(False), 1), else_=0)), 0),
    ).filter(
        models.Submission.submitted_at >= utc_start,
        models.Submission.submitted_at < utc_end,
    ).one()
    return int(answered_cnt or 0), int(correct_cnt or 0), int(wrong_cnt or 0)


def _ensure_activity_and_apply(
    db: Session,
    day: date,
    *,
    update_values: dict,
    is_correct: Optional[bool],
    submission: Optional[models.Submission] = None,
    tz=None,
):
    """作答与 pending 补判共用的 Activity 原子更新/重建逻辑。

    - 若当天 Activity 行已存在：直接原子 UPDATE；
    - 若缺失：先插入主键占位行取得当天记录的排他写入权，再从 submissions 重建完整统计
      （当前事务已 flush 的作答或补判变更会自然纳入聚合），随后其他并发事务在
      IntegrityError 竞争失败后回退到原子 UPDATE 叠加自己的增量，避免漏计或重复计数。
    """
    updated = (
        db.query(models.Activity)
        .filter(models.Activity.day == day)
        .update(update_values, synchronize_session=False)
    )
    if updated:
        return

    try:
        with db.begin_nested():
            db.add(models.Activity(day=day, answered=0, correct=0, wrong=0))
            db.flush()
            answered_cnt, correct_cnt, wrong_cnt = _aggregate_submissions_for_day(db, day, tz=tz)
            utc_start, utc_end = local_day_utc_bounds(day, tz=tz)
            sub_ts = submission.submitted_at if submission is not None else None
            sub_counted = (
                submission is not None
                and sub_ts is not None
                and utc_start <= sub_ts < utc_end
            )
            if not sub_counted:
                # 直接调用辅助函数（未附带 Submission）或历史 submitted_at 为空/跨日时，
                # 兜底计入本次事件，确保统计不会少计。
                answered_cnt += 1
                if is_correct is True:
                    correct_cnt += 1
                elif is_correct is False:
                    wrong_cnt += 1
            answered_cnt = max(answered_cnt, correct_cnt + wrong_cnt, 1)
            db.query(models.Activity).filter(models.Activity.day == day).update(
                {"answered": answered_cnt, "correct": correct_cnt, "wrong": wrong_cnt},
                synchronize_session=False,
            )
            db.flush()
    except IntegrityError:
        db.query(models.Activity).filter(models.Activity.day == day).update(
            update_values, synchronize_session=False,
        )


def record_submission_activity(
    db: Session,
    is_correct: Optional[bool],
    day: Optional[date] = None,
    *,
    submission: Optional[models.Submission] = None,
    tz=None,
):
    """记录一次新作答的热力图统计；若当天 Activity 缺失则先从 submissions 重建完整历史。"""
    activity_day = day or local_now(tz).date()
    values = {
        models.Activity.answered: func.coalesce(models.Activity.answered, 0) + 1,
    }
    if is_correct is True:
        values[models.Activity.correct] = func.coalesce(models.Activity.correct, 0) + 1
    elif is_correct is False:
        values[models.Activity.wrong] = func.coalesce(models.Activity.wrong, 0) + 1
    _ensure_activity_and_apply(
        db,
        activity_day,
        update_values=values,
        is_correct=is_correct,
        submission=submission,
        tz=tz,
    )


def record_pending_completion_activity(
    db: Session,
    day: date,
    is_correct: bool,
    *,
    submission: Optional[models.Submission] = None,
    tz=None,
):
    """记录一次 pending 补判完成的正误计数；若当天 Activity 缺失则重建完整历史。"""
    field = models.Activity.correct if is_correct else models.Activity.wrong
    new_graded = (
        func.coalesce(models.Activity.correct, 0)
        + func.coalesce(models.Activity.wrong, 0)
        + 1
    )
    cur_answered = func.coalesce(models.Activity.answered, 0)
    # answered 必须排在 field 之前更新，确保 MySQL 从左到右计算 SET 时读到更新前的 correct/wrong。
    values = {
        models.Activity.answered: case((cur_answered < new_graded, new_graded), else_=cur_answered),
        field: func.coalesce(field, 0) + 1,
    }
    _ensure_activity_and_apply(
        db,
        day,
        update_values=values,
        is_correct=is_correct,
        submission=submission,
        tz=tz,
    )


def reconcile_activity(
    db: Session,
    day: Optional[date] = None,
    *,
    tz=None,
    apply: bool = False,
) -> dict:
    """核对并可选修复已存在的历史不完整 Activity 行（调用方负责 commit）。

    - ``day`` 指定时仅核对/修复该本地自然日；
    - ``day`` 为 ``None`` 时扫描所有带 ``submitted_at`` 的作答并按本地日汇总比对；
    - 仅修复存在对应提交记录的缺失或不一致日期，不删除仅在历史表留存的旧日行。
    """
    expected_by_day: dict[date, tuple[int, int, int]] = {}
    if day is not None:
        totals = _aggregate_submissions_for_day(db, day, tz=tz)
        if totals[0] > 0:
            expected_by_day[day] = totals
    else:
        rows = db.query(models.Submission.submitted_at, models.Submission.is_correct).filter(
            models.Submission.submitted_at.isnot(None)
        ).all()
        buckets: dict[date, list[int]] = {}
        for submitted_at, is_correct in rows:
            local_day = utc_to_local(submitted_at, tz=tz).date()
            bucket = buckets.setdefault(local_day, [0, 0, 0])
            bucket[0] += 1
            if is_correct is True:
                bucket[1] += 1
            elif is_correct is False:
                bucket[2] += 1
        expected_by_day = {d: (vals[0], vals[1], vals[2]) for d, vals in buckets.items()}

    mismatches = []
    repaired = 0
    for target_day in sorted(expected_by_day):
        expected = expected_by_day[target_day]
        existing = db.get(models.Activity, target_day)
        before = (
            (int(existing.answered or 0), int(existing.correct or 0), int(existing.wrong or 0))
            if existing is not None
            else None
        )
        if before == expected:
            continue
        mismatches.append({
            "day": target_day.isoformat(),
            "before": before,
            "expected": expected,
        })
        if apply:
            if existing is None:
                db.add(models.Activity(
                    day=target_day,
                    answered=expected[0],
                    correct=expected[1],
                    wrong=expected[2],
                ))
            else:
                db.query(models.Activity).filter(models.Activity.day == target_day).update(
                    {"answered": expected[0], "correct": expected[1], "wrong": expected[2]},
                    synchronize_session=False,
                )
            repaired += 1
    if apply and repaired:
        db.flush()
    return {
        "checked_days": len(expected_by_day),
        "mismatches": mismatches,
        "repaired": repaired,
    }
