"""隔离的学习统计、时区边界和历史记录回归。"""
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from fastapi import HTTPException, Response
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from backend import app, learning, mastery_routes, models, notes_routes


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    models.Base.metadata.create_all(engine)
    try:
        with Session(engine, autoflush=False) as session:
            yield session
    finally:
        engine.dispose()


def _count_queries(db):
    queries = []

    @event.listens_for(db.get_bind(), "before_cursor_execute")
    def count(conn, cursor, stmt, params, context, many):
        if stmt.lstrip().upper().startswith("SELECT"):
            queries.append(stmt)

    return queries


def _clock(monkeypatch, zone, local_time):
    monkeypatch.setenv("APP_TIMEZONE", zone)
    now = datetime.fromisoformat(local_time).replace(tzinfo=ZoneInfo(zone))
    monkeypatch.setattr(app, "local_now", lambda: now, raising=False)
    return now


def _focus(start, minutes, kind="focus", completed=True):
    return models.FocusSession(started_at=datetime.fromisoformat(start), actual_minutes=minutes,
                               kind=kind, completed=completed)


def test_stats_follow_one_local_calendar_across_month_and_week(db, monkeypatch):
    _clock(monkeypatch, "Asia/Shanghai", "2024-04-01T00:30")
    db.add_all([
        _focus("2024-03-31T15:59:59", 9, "pomodoro"),
        _focus("2024-03-31T16:00", 20, "pomodoro"),
        _focus("2024-04-01T00:01", 10),
        _focus("2024-04-01T00:02", 25, completed=False),
        _focus("2024-04-01T00:03", 5, "break"),
        _focus("2024-04-01T00:31", 12),
        models.Activity(day=date(2024, 3, 31), answered=2, correct=0, wrong=2),
        models.Activity(day=date(2024, 4, 1), answered=3, correct=1, wrong=1),
        models.Activity(day=date(2024, 4, 2), answered=1, correct=0, wrong=1),
        models.GrowthGoal(month="2024-04", target=None),
        *[models.Submission(question_id=1, is_correct=v) for v in (True, False, None)],
    ])
    db.commit()
    queries = _count_queries(db)
    stats = app.pomodoro_stats(db)
    assert stats["today"] == {"minutes": 30, "count": 2}
    assert stats["week"] == stats["month"] == {"minutes": 30}
    assert len(stats["heatmap"]) == 119
    assert stats["heatmap"][-8] == {"day": "2024-03-31", "minutes": 9}
    assert stats["week_overview"] == [{"minutes": 30}] + [{"minutes": 0}] * 6
    assert len(queries) == 1
    queries.clear()
    summary = app.growth_summary(db)
    assert summary["report"]["week"] == summary["report"]["month"] == {
        "answered": 3, "correct": 1, "wrong": 1, "accuracy": 50.0, "focus_minutes": 30,
    }
    assert summary["streak"] == summary["longest_streak"] == 2
    assert summary["focus_minutes_total"] == 39
    assert summary["goal"] == {"month": "2024-04", "target": 100, "current": 3, "percent": 3.0}
    assert sum("focus_sessions" in query for query in queries) == 1
    queries.clear()
    stats = app.admin_stats(db)
    assert stats["accuracy"] == 50.0
    assert stats["total_submissions"] == 3
    assert [a["day"] for a in stats["activity"]] == ["2024-03-31", "2024-04-01"]
    assert sum("submissions" in query for query in queries) == 1
    assert app.get_growth_goal(db) == {"month": "2024-04", "target": 100}
    assert app.set_growth_goal(app.GrowthGoalSet(target=5), db)["month"] == "2024-04"
    assert app.growth_summary(db)["goal"]["percent"] == 60.0


def test_dst_elapsed_minutes_and_intramonth_split(db, monkeypatch):
    _clock(monkeypatch, "America/New_York", "2024-03-10T03:10")
    app.pomodoro_complete(app.PomodoroCompleteIn(minutes=25), db)
    session = db.query(models.FocusSession).one()
    assert session.started_at == datetime(2024, 3, 10, 1, 45)
    assert session.ended_at == datetime(2024, 3, 10, 3, 10)
    db.add_all([
        _focus("2024-03-10T04:59:59", 9, "pomodoro"),
        _focus("2024-03-10T05:00", 7, "pomodoro"),
        _focus("2024-03-01T05:00", 10, "pomodoro"),
    ])
    db.commit()
    stats = app.pomodoro_stats(db)
    assert stats["today"] == {"minutes": 32, "count": 2}
    assert stats["week"]["minutes"] == 41
    assert stats["month"]["minutes"] == 51
    report = app.growth_summary(db)["report"]
    assert report["week"]["focus_minutes"] == 41
    assert report["month"]["focus_minutes"] == 51


def test_history_check_cost_and_transactional_repair(db):
    day = date(2023, 1, 1)
    for i in range(365):
        db.add(models.Submission(question_id=i + 1, submitted_at=datetime(2023, 1, 1)
                                 + timedelta(days=i), is_correct=True))
    db.add(models.Activity(day=day, answered=2, correct=0, wrong=2))
    db.add(models.Activity(day=date(2022, 1, 1), answered=9))
    db.commit()
    queries = _count_queries(db)
    check = learning.reconcile_activity(db, tz=timezone.utc)
    assert check["checked_days"] == len(check["mismatches"]) == 365
    assert check["repaired"] == 0
    assert len(queries) <= 2
    existing = db.get(models.Activity, day)
    assert learning.reconcile_activity(db, tz=timezone.utc, apply=True)["repaired"] == 365
    assert (existing.answered, existing.correct, existing.wrong) == (1, 1, 0)
    assert not learning.reconcile_activity(db, tz=timezone.utc)["mismatches"]
    assert db.get(models.Activity, date(2022, 1, 1)).answered == 9
    db.rollback()
    assert db.get(models.Activity, day).answered == 2
    assert db.get(models.Activity, day + timedelta(days=1)) is None


def test_repeated_miss_keeps_deadline_and_invalidates_old_feedback(db):
    now = datetime(2024, 1, 1)
    db.add_all([
        models.Question(id=1, question_text="sample"),
        models.WrongBook(question_id=1, wrong_count=1),
        models.ReviewSchedule(question_id=1, version=2, stage=1, status="pending",
                              next_review_at=now, review_count=3),
        models.ReviewSchedule(question_id=2, version=4, next_review_at=now, status="pending"),
        models.Settings(id=2, schedule_mode="sm2"),
    ])
    db.commit()
    learning._update_wrong_book(db, 1, "new attempt", "", now + timedelta(hours=1))
    learning._ensure_review_schedule(db, 1, now + timedelta(hours=1))
    db.commit()
    row = db.query(models.ReviewSchedule).filter_by(question_id=1).one()
    assert row.next_review_at == now
    assert (row.version, row.review_count) == (2, 3)
    response = Response()
    due = app.get_due(response, 1, db)
    assert due[0]["active_schedule_mode"] == "ebbinghaus"
    assert due[0]["wrong_count"] == 2
    assert int(response.headers["X-Review-Total-Due"]) == app.admin_stats(db)["review_due_count"] == 1
    with pytest.raises(HTTPException) as error:
        app.review_feedback(1, app.ReviewFeedback(expected_version=2, expected_wrong_count=1), db)
    assert error.value.status_code == 409
    db.rollback()
    current = app.ReviewFeedback(expected_version=2, expected_wrong_count=2)
    assert app.review_feedback(1, current, db)["version"] == 3
    assert not db.in_transaction()


def test_legacy_missing_deadline_and_blank_reason(db):
    now = datetime(2024, 1, 1)
    db.add_all([
        models.Question(id=1, question_text="sample"),
        models.Question(id=2, question_text="sample"),
        models.ReviewSchedule(question_id=1, next_review_at=None, status=None),
        models.WrongBook(question_id=1, error_reason="   "),
        models.WrongBook(question_id=2, error_reason="50%_"),
    ])
    db.commit()
    learning._ensure_review_schedule(db, 1, now)
    db.commit()
    row = db.query(models.ReviewSchedule).one()
    assert row.next_review_at > now and row.status == "pending"
    groups = app.get_wrong_book(only_reviewing=True, group_by_reason=True, db=db)["groups"]
    assert {group["reason"] for group in groups} == {"未归类", "50%_"}
    assert [x["question_id"] for x in app.get_wrong_book(error_reason="%_", db=db)] == [2]


def test_mastered_page_and_filtered_bulk_restore(db):
    old = datetime(2022, 2, 2)
    for i in range(1, 1103):
        db.add(models.Question(id=i, question_text="sample", category=None if i <= 1101 else "cat"))
        db.add(models.QuestionMastery(question_id=i, mastered_at=old))
    db.commit()
    queries = _count_queries(db)
    page = mastery_routes.list_mastered("未分类", 2, 1, db)
    assert page["total"] == len(page["ids"]) == 1101
    assert [x["id"] for x in page["items"]] == [1100, 1099]
    assert len(queries) == 2
    assert all("reference_answer" not in query for query in queries)
    queries.clear()
    request = mastery_routes.RestoreMasteredIn(category="未分类", older_than_days=2)
    assert mastery_routes.restore_mastered_batch(request, db) == {
        "ok": True, "restored": 1101, "mastered_count": 1,
    }
    assert len(queries) == 1
    assert db.query(models.QuestionMastery).one().question_id == 1102


def test_experience_and_notes_validate_without_losing_formatting(db):
    for values in ({"company": " ", "content": "x"}, {"company": "x", "content": "\t"},
                   {"company": "x", "content": "x", "role": "a" * 101}):
        with pytest.raises(ValidationError):
            app.InterviewExpIn(**values)
    with pytest.raises(ValidationError):
        notes_routes.NoteIn(content="\n ")
    assert notes_routes.NoteIn(content="    indented").content == "    indented"
    db.add(models.InterviewExp(company="sample", content="legacy"))
    db.commit()
    app.add_experience(app.InterviewExpIn(company="  Ab_  ", content="abc"), db)
    assert not db.in_transaction()
    assert [row["company"] for row in app.list_experiences("b_", db)] == ["Ab_"]
    for item in app.list_experiences(db=db):
        app.InterviewExpOut.model_validate(item)
