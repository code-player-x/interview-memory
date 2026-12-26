"""后台任务的故障隔离，所有外部请求均由本地替身处理。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest

from backend import judge, models, retry, scheduler
from backend.retry_models import JudgmentRetry
from backend.scheduler_models import DailyReviewDelivery


@pytest.mark.parametrize("failure", ["claim", "defer"])
def test_retry_failure_is_local_to_one_submission(cross_backend_db, monkeypatch, failure):
    _, sessions = cross_backend_db
    monkeypatch.setattr(retry, "SessionLocal", sessions)
    monkeypatch.setattr(retry, "has_remote_judge", lambda: True)
    now = datetime(2026, 1, 1, 12)
    monkeypatch.setattr(retry, "utcnow_naive", lambda: now)
    with sessions.begin() as db:
        db.add(models.Question(id=1, question_text="q", created_at=now - timedelta(days=1)))
        for sid in (1, 2, 3):
            db.add(models.Submission(id=sid, question_id=1, judge_by="pending",
                                     submitted_at=now, user_answer=str(sid)))
            db.add(JudgmentRetry(submission_id=sid, activity_day=now.date(),
                                 next_attempt_at=now, question_text="q"))

    original_claim = retry._claim

    def claim(sid, at):
        if sid == 2 and failure == "claim":
            raise RuntimeError("claim unavailable")
        return original_claim(sid, at)

    async def grade(question, reference, answer):
        if answer == "2":
            raise RuntimeError("judge unavailable")
        return True, "ok", "", "agent"

    def defer(*args):
        raise RuntimeError("defer unavailable")

    monkeypatch.setattr(retry, "_claim", claim)
    monkeypatch.setattr(retry, "judge", grade)
    monkeypatch.setattr(retry, "_defer", defer)
    assert retry.run_pending_retries() == 2
    with sessions() as db:
        assert [row.judge_by for row in db.query(models.Submission).order_by(models.Submission.id)] == [
            "agent", "pending", "agent",
        ]
        assert db.query(JudgmentRetry).one().submission_id == 2
        activity = db.query(models.Activity).one()
        assert (activity.answered, activity.correct) == (3, 2)


@pytest.mark.parametrize("port", ["invalid", "0", "65536"])
def test_invalid_smtp_port_does_not_consume_today(cross_backend_db, monkeypatch, port):
    _, sessions = cross_backend_db
    monkeypatch.setattr(scheduler, "SessionLocal", sessions)
    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_USER", "user@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "test-only")
    monkeypatch.setenv("SMTP_PORT", port)
    calls = []

    def send(*args):
        calls.append(args[0])
        return True

    monkeypatch.setattr(scheduler, "send_review_email", send)
    with sessions.begin() as db:
        db.add(models.Settings(id=1, email="reader@example.test"))
        db.add(models.Question(id=1, question_text="q"))
        db.add(models.ReviewSchedule(question_id=1, status="pending", next_review_at=datetime(2026, 1, 1)))
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    assert scheduler.run_daily_review(now=now) == 0
    with sessions() as db:
        assert not db.query(DailyReviewDelivery).count()
    monkeypatch.setenv("SMTP_PORT", "465")
    assert scheduler.run_daily_review(now=now) == 1
    assert scheduler.run_daily_review(now=now) == 0
    assert calls == ["reader@example.test"]


def test_daily_review_ignores_unrelated_settings(cross_backend_db, monkeypatch):
    _, sessions = cross_backend_db
    monkeypatch.setattr(scheduler, "SessionLocal", sessions)
    monkeypatch.setattr(scheduler, "_smtp_configured", lambda: True)
    calls = []
    monkeypatch.setattr(scheduler, "send_review_email", lambda *args: calls.append(args[0]))
    with sessions.begin() as db:
        db.add(models.Settings(id=2, email="legacy@example.test", push_time="12:00"))
        db.add(models.Question(id=1, question_text="q"))
        db.add(models.ReviewSchedule(question_id=1, status="pending", next_review_at=datetime(2026, 1, 1)))
    assert scheduler.run_daily_review(now=datetime(2026, 1, 2, tzinfo=timezone.utc)) == 0
    assert calls == []
    assert scheduler._configured_push_time() == (9, 0)


@pytest.mark.parametrize("field, invalid", [("explanation", "\ud800"), ("error_reason", "a\x00b")])
def test_judge_rejects_text_that_cannot_be_stored(monkeypatch, field, invalid):
    async def agent(*args):
        return judge._parse_judgment({"is_correct": False, field: invalid}, "agent")

    monkeypatch.setattr(judge, "_agent_judge", agent)
    result = asyncio.run(judge.judge("q", "ref", "answer"))
    assert result[0] is None and result[3] == "pending"


def test_judge_has_a_total_deadline_even_if_data_keeps_arriving(monkeypatch):
    async def slow_agent(*args):
        for _ in range(10):
            await asyncio.sleep(0.01)
        return True, "ok", "", "agent"

    monkeypatch.setattr(judge, "_agent_judge", slow_agent)
    monkeypatch.setattr(judge, "REMOTE_TIMEOUT_SECONDS", 0.02)
    result = asyncio.run(judge.judge("q", "ref", "answer"))
    assert result[0] is None and result[3] == "pending"


def test_concurrent_scheduler_events_preserve_both_jobs(monkeypatch):
    from apscheduler.events import EVENT_JOB_EXECUTED, JobExecutionEvent
    from apscheduler.schedulers.background import BackgroundScheduler

    monkeypatch.setattr(BackgroundScheduler, "start", lambda self: None)
    worker = scheduler.start_scheduler()
    previous = worker.last_events
    barrier = Barrier(2)

    class SimultaneousClock:
        @staticmethod
        def now(tz):
            barrier.wait(timeout=5)
            return datetime.now(tz)

    monkeypatch.setattr(scheduler, "datetime", SimultaneousClock)
    jobs = ("daily_review", "pending_judgments")
    events = [JobExecutionEvent(EVENT_JOB_EXECUTED, job, "default", datetime.now(timezone.utc))
              for job in jobs]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker._dispatch_event, events))
    assert set(worker.last_events) == set(jobs)
    assert previous == {}
