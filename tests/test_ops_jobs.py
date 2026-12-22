"""Observability tests for GET /api/admin/jobs."""
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import backend.app as appmod
from backend import models, scheduler as scheduler_mod
from backend.db import get_db
from backend.retry_models import JudgmentRetry
from backend.scheduler import _NullScheduler
from backend.scheduler_models import DailyReviewDelivery


def _assert_utc_iso(raw: str, expected: datetime | None = None) -> datetime:
    assert isinstance(raw, str)
    assert raw.endswith("Z")
    parsed = datetime.fromisoformat(raw)
    assert parsed.tzinfo == timezone.utc
    if expected is not None:
        expected_utc = (
            expected.replace(tzinfo=timezone.utc)
            if expected.tzinfo is None
            else expected.astimezone(timezone.utc)
        )
        assert parsed == expected_utc
    return parsed


@pytest.fixture
def ops_api(cross_backend_db, monkeypatch):
    _engine, sessions = cross_backend_db

    def dependency():
        with sessions() as db:
            yield db

    monkeypatch.setenv("SCHEDULER_ENABLED", "0")
    monkeypatch.setattr(appmod, "init_db", lambda: None)
    appmod.app.dependency_overrides[get_db] = dependency
    previous_scheduler = getattr(appmod.app.state, "scheduler", None)
    try:
        with TestClient(appmod.app) as client:
            yield client, sessions
    finally:
        appmod.app.state.scheduler = previous_scheduler
        appmod.app.dependency_overrides.pop(get_db, None)


def test_scheduler_status_transitions_and_next_runs(ops_api, monkeypatch):
    client, _sessions = ops_api

    # 1. Disabled when app.state.scheduler is None
    monkeypatch.setattr(appmod.app.state, "scheduler", None, raising=False)
    disabled = client.get("/api/admin/jobs")
    assert disabled.status_code == 200
    body = disabled.json()
    assert set(body) == {
        "scheduler",
        "last_worker_events",
        "next_runs",
        "queued_judgments",
        "oldest_scheduled_retry_utc",
        "pending_submissions",
        "oldest_pending_submission_utc",
        "latest_delivery",
    }
    assert body["scheduler"] == "disabled"
    assert body["next_runs"] == {}
    assert body["last_worker_events"] == {}
    assert body["queued_judgments"] == 0
    assert body["oldest_scheduled_retry_utc"] is None
    assert body["pending_submissions"] == 0
    assert body["oldest_pending_submission_utc"] is None
    assert body["latest_delivery"] is None

    # 2. Unavailable when app.state.scheduler is _NullScheduler()
    monkeypatch.setattr(appmod.app.state, "scheduler", _NullScheduler(), raising=False)
    unavailable = client.get("/api/admin/jobs").json()
    assert unavailable["scheduler"] == "unavailable"
    assert unavailable["next_runs"] == {}
    assert unavailable["last_worker_events"] == {}

    # 3. Running when an active scheduler with jobs and events is attached
    next_daily = datetime(2026, 5, 1, 9, 0, tzinfo=timezone.utc)
    next_retry = datetime(2026, 5, 1, 9, 1, tzinfo=timezone.utc)
    events = {
        "daily_review": {"at": "2026-05-01T08:59:00+00:00", "outcome": "returned"},
        "pending_judgments": {"at": "2026-05-01T08:59:30+00:00", "outcome": "returned"},
    }

    class RunningStub:
        running = True
        last_events = events

        def get_jobs(self):
            return [
                SimpleNamespace(id="daily_review", next_run_time=next_daily),
                SimpleNamespace(id="pending_judgments", next_run_time=next_retry),
            ]

    monkeypatch.setattr(appmod.app.state, "scheduler", RunningStub(), raising=False)
    running = client.get("/api/admin/jobs").json()
    assert running["scheduler"] == "running"
    assert running["last_worker_events"] == events
    assert running["next_runs"] == {
        "daily_review": next_daily.isoformat().replace("+00:00", "Z")
        if running["next_runs"]["daily_review"].endswith("Z")
        else next_daily.isoformat(),
        "pending_judgments": next_retry.isoformat().replace("+00:00", "Z")
        if running["next_runs"]["pending_judgments"].endswith("Z")
        else next_retry.isoformat(),
    }
    assert datetime.fromisoformat(running["next_runs"]["daily_review"]) == next_daily
    assert datetime.fromisoformat(running["next_runs"]["pending_judgments"]) == next_retry


def test_pending_submissions_and_retry_queue_metrics(ops_api):
    client, sessions = ops_api

    legacy_time = datetime(2026, 4, 28, 10, 0, 0)
    queued_old_sub_time = datetime(2026, 4, 29, 11, 0, 0)
    queued_new_sub_time = datetime(2026, 4, 30, 12, 0, 0)
    retry_earlier = datetime(2026, 5, 1, 8, 15, 0)
    retry_later = datetime(2026, 5, 1, 8, 45, 0)

    with sessions() as db:
        # Unqueued legacy pending submission (oldest pending submission, not in JudgmentRetry)
        legacy_sub = models.Submission(
            question_id=1,
            user_answer="legacy pending answer",
            is_correct=None,
            judge_by="pending",
            submitted_at=legacy_time,
        )
        # Two queued pending submissions
        queued_sub_a = models.Submission(
            question_id=2,
            user_answer="queued answer a",
            is_correct=None,
            judge_by="pending",
            submitted_at=queued_old_sub_time,
        )
        queued_sub_b = models.Submission(
            question_id=3,
            user_answer="queued answer b",
            is_correct=None,
            judge_by="pending",
            submitted_at=queued_new_sub_time,
        )
        # Non-pending submissions that must be excluded from pending counts
        graded_sub = models.Submission(
            question_id=4,
            user_answer="graded answer",
            is_correct=True,
            judge_by="agent",
            submitted_at=datetime(2026, 4, 20, 0, 0, 0),
        )
        settled_pending_label = models.Submission(
            question_id=5,
            user_answer="already graded",
            is_correct=False,
            judge_by="pending",
            submitted_at=datetime(2026, 4, 21, 0, 0, 0),
        )
        db.add_all([legacy_sub, queued_sub_a, queued_sub_b, graded_sub, settled_pending_label])
        db.flush()

        db.add_all([
            JudgmentRetry(
                submission_id=queued_sub_a.id,
                activity_day=date(2026, 4, 29),
                question_text="Q2",
                reference_answer="R2",
                attempts=1,
                next_attempt_at=retry_later,
            ),
            JudgmentRetry(
                submission_id=queued_sub_b.id,
                activity_day=date(2026, 4, 30),
                question_text="Q3",
                reference_answer="R3",
                attempts=0,
                next_attempt_at=retry_earlier,
            ),
        ])
        db.commit()

    status = client.get("/api/admin/jobs").json()
    assert status["queued_judgments"] == 2
    _assert_utc_iso(status["oldest_scheduled_retry_utc"], retry_earlier)
    assert status["pending_submissions"] == 3
    _assert_utc_iso(status["oldest_pending_submission_utc"], legacy_time)


def test_latest_delivery_tie_breaker_uses_delivery_key_desc(ops_api):
    client, sessions = ops_api
    shared_claim_time = datetime(2026, 5, 1, 9, 0, 0)
    with sessions() as db:
        db.add_all([
            DailyReviewDelivery(
                delivery_key="a" * 64,
                delivery_day=date(2026, 5, 1),
                status="unknown",
                item_count=2,
                claimed_at=shared_claim_time,
                finished_at=shared_claim_time + timedelta(seconds=5),
            ),
            DailyReviewDelivery(
                delivery_key="f" * 64,
                delivery_day=date(2026, 5, 2),
                status="sent",
                item_count=4,
                claimed_at=shared_claim_time,
                finished_at=shared_claim_time + timedelta(seconds=8),
            ),
        ])
        db.commit()

    latest = client.get("/api/admin/jobs").json()["latest_delivery"]
    assert latest["day"] == "2026-05-02"
    assert latest["status"] == "sent"
    assert latest["items"] == 4
    _assert_utc_iso(latest["claimed_at_utc"], shared_claim_time)
    _assert_utc_iso(latest["finished_at_utc"], shared_claim_time + timedelta(seconds=8))


def test_worker_return_vs_smtp_confirmation_and_listener_events(ops_api, monkeypatch):
    from apscheduler.events import (
        EVENT_JOB_ERROR,
        EVENT_JOB_EXECUTED,
        EVENT_JOB_MISSED,
        JobExecutionEvent,
    )

    client, sessions = ops_api
    monkeypatch.setattr(scheduler_mod, "SessionLocal", sessions)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_USER", "mailer@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "smtp-secret-value")

    day1 = datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc)
    day2 = datetime(2026, 5, 2, 10, 0, tzinfo=timezone.utc)

    with sessions() as db:
        q = models.Question(
            category="OS",
            question_text="Explain virtual memory.",
            reference_answer="Page tables map virtual addresses to physical frames.",
        )
        db.add(q)
        db.flush()
        db.add(models.Settings(id=1, email="user@example.test", push_time="09:00"))
        db.add(models.WrongBook(
            question_id=q.id,
            first_wrong_at=datetime(2026, 4, 25, 8, 0),
            wrong_count=1,
            last_user_answer="some wrong answer",
            mastery="learning",
            updated_at=datetime(2026, 4, 25, 8, 0),
        ))
        db.add(models.ReviewSchedule(
            question_id=q.id,
            stage=1,
            next_review_at=datetime(2026, 4, 30, 0, 0),
            review_count=0,
            status="pending",
        ))
        db.commit()

    # Start a real APScheduler instance so its actual `remember` listener is registered
    real_sched = scheduler_mod.start_scheduler()
    try:
        assert getattr(real_sched, "running", False) is True
        monkeypatch.setattr(appmod.app.state, "scheduler", real_sched, raising=False)

        # Day 1: SMTP returns False -> task returns cleanly (0), delivery status is "unknown",
        # while APScheduler's EVENT_JOB_EXECUTED listener separately records "returned".
        monkeypatch.setattr(scheduler_mod, "send_review_email", lambda *a, **k: False)
        assert scheduler_mod.run_daily_review(respect_schedule=False, now=day1) == 0
        real_sched._dispatch_event(
            JobExecutionEvent(EVENT_JOB_EXECUTED, "daily_review", "default", day1)
        )

        after_fail = client.get("/api/admin/jobs").json()
        assert after_fail["scheduler"] == "running"
        assert set(after_fail["next_runs"]) == {"daily_review", "pending_judgments"}
        assert after_fail["last_worker_events"]["daily_review"]["outcome"] == "returned"
        assert after_fail["last_worker_events"]["daily_review"]["at"]
        delivery_day1 = after_fail["latest_delivery"]
        assert delivery_day1["day"] == "2026-05-01"
        assert delivery_day1["status"] == "unknown"
        assert delivery_day1["items"] == 1
        _assert_utc_iso(delivery_day1["claimed_at_utc"], day1)
        assert delivery_day1["finished_at_utc"] is not None
        _assert_utc_iso(delivery_day1["finished_at_utc"])

        # Listener also records "error" and "missed" outcomes distinctly.
        real_sched._dispatch_event(
            JobExecutionEvent(EVENT_JOB_ERROR, "pending_judgments", "default", day1)
        )
        real_sched._dispatch_event(
            JobExecutionEvent(EVENT_JOB_MISSED, "daily_review", "default", day1)
        )
        after_events = client.get("/api/admin/jobs").json()
        assert after_events["last_worker_events"]["pending_judgments"]["outcome"] == "error"
        assert after_events["last_worker_events"]["daily_review"]["outcome"] == "missed"

        # Day 2: SMTP returns True -> delivery status is "sent" with claimed_at_utc and finished_at_utc.
        monkeypatch.setattr(scheduler_mod, "send_review_email", lambda *a, **k: True)
        assert scheduler_mod.run_daily_review(respect_schedule=False, now=day2) == 1
        real_sched._dispatch_event(
            JobExecutionEvent(EVENT_JOB_EXECUTED, "daily_review", "default", day2)
        )

        after_ok = client.get("/api/admin/jobs").json()
        assert after_ok["last_worker_events"]["daily_review"]["outcome"] == "returned"
        delivery_day2 = after_ok["latest_delivery"]
        assert delivery_day2["day"] == "2026-05-02"
        assert delivery_day2["status"] == "sent"
        assert delivery_day2["items"] == 1
        _assert_utc_iso(delivery_day2["claimed_at_utc"], day2)
        assert delivery_day2["finished_at_utc"] is not None
        _assert_utc_iso(delivery_day2["finished_at_utc"])
    finally:
        real_sched.shutdown(wait=True)


def test_admin_jobs_omits_recipient_answers_and_secrets(ops_api, monkeypatch):
    client, sessions = ops_api
    secret_email = "secret-recipient@private.example"
    secret_answer = "SUPER_SECRET_USER_ANSWER_42"
    secret_question = "PRIVATE_QUESTION_TEXT_99"
    secret_ref = "PRIVATE_REFERENCE_ANSWER_88"
    secret_smtp_user = "smtp-secret-user@private.example"
    secret_smtp_pass = "smtp-top-secret-password-xyz"
    secret_llm_key = "sk-llm-super-secret-key-987654"

    monkeypatch.setattr(scheduler_mod, "SessionLocal", sessions)
    monkeypatch.setenv("SMTP_HOST", "smtp.private.example")
    monkeypatch.setenv("SMTP_USER", secret_smtp_user)
    monkeypatch.setenv("SMTP_PASSWORD", secret_smtp_pass)
    monkeypatch.setenv("OPENAI_API_KEY", secret_llm_key)
    monkeypatch.setenv("LLM_API_KEY", secret_llm_key)
    monkeypatch.setattr(scheduler_mod, "send_review_email", lambda *a, **k: True)

    with sessions() as db:
        q = models.Question(
            category="Security",
            question_text=secret_question,
            reference_answer=secret_ref,
        )
        db.add(q)
        db.flush()
        db.add(models.Settings(id=1, email=secret_email, push_time="09:00"))
        db.add(models.WrongBook(
            question_id=q.id,
            first_wrong_at=datetime(2026, 4, 20, 0, 0),
            wrong_count=2,
            last_user_answer=secret_answer,
            mastery="learning",
            updated_at=datetime(2026, 4, 20, 0, 0),
        ))
        db.add(models.ReviewSchedule(
            question_id=q.id,
            stage=1,
            next_review_at=datetime(2026, 4, 25, 0, 0),
            review_count=0,
            status="pending",
        ))
        sub = models.Submission(
            question_id=q.id,
            user_answer=secret_answer,
            is_correct=None,
            judge_by="pending",
            submitted_at=datetime(2026, 5, 1, 7, 0, 0),
        )
        db.add(sub)
        db.flush()
        db.add(JudgmentRetry(
            submission_id=sub.id,
            activity_day=date(2026, 5, 1),
            question_text=secret_question,
            reference_answer=secret_ref,
            attempts=1,
            next_attempt_at=datetime(2026, 5, 1, 7, 5, 0),
        ))
        db.commit()

    assert scheduler_mod.run_daily_review(
        respect_schedule=False,
        now=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
    ) == 1

    response = client.get("/api/admin/jobs")
    assert response.status_code == 200
    raw = response.text
    for sensitive in (
        secret_email,
        secret_answer,
        secret_question,
        secret_ref,
        secret_smtp_user,
        secret_smtp_pass,
        secret_llm_key,
    ):
        assert sensitive not in raw

    payload = response.json()
    assert set(payload["latest_delivery"]) == {
        "day",
        "status",
        "items",
        "claimed_at_utc",
        "finished_at_utc",
    }
    _assert_utc_iso(payload["oldest_scheduled_retry_utc"], datetime(2026, 5, 1, 7, 5, 0))
    _assert_utc_iso(payload["oldest_pending_submission_utc"], datetime(2026, 5, 1, 7, 0, 0))
    _assert_utc_iso(payload["latest_delivery"]["claimed_at_utc"], datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc))
    _assert_utc_iso(payload["latest_delivery"]["finished_at_utc"])


def test_daily_review_future_now_utc_timestamps_monotonic(ops_api, monkeypatch):
    client, sessions = ops_api
    monkeypatch.setattr(scheduler_mod, "SessionLocal", sessions)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_USER", "mailer@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "smtp-secret-value")
    monkeypatch.setattr(scheduler_mod, "send_review_email", lambda *a, **k: True)

    future_now = datetime(2099, 1, 1, 10, 0, tzinfo=timezone.utc)

    with sessions() as db:
        q = models.Question(
            category="Network",
            question_text="Explain TCP handshake.",
            reference_answer="SYN, SYN-ACK, ACK.",
        )
        db.add(q)
        db.flush()
        db.add(models.Settings(id=1, email="user@example.test", push_time="09:00"))
        db.add(models.WrongBook(
            question_id=q.id,
            first_wrong_at=datetime(2026, 4, 25, 8, 0),
            wrong_count=1,
            last_user_answer="wrong",
            mastery="learning",
            updated_at=datetime(2026, 4, 25, 8, 0),
        ))
        db.add(models.ReviewSchedule(
            question_id=q.id,
            stage=1,
            next_review_at=datetime(2026, 4, 30, 0, 0),
            review_count=0,
            status="pending",
        ))
        db.commit()

    assert scheduler_mod.run_daily_review(respect_schedule=False, now=future_now) == 1

    latest = client.get("/api/admin/jobs").json()["latest_delivery"]
    assert latest["day"] == "2099-01-01"
    assert latest["status"] == "sent"
    claimed_at = _assert_utc_iso(latest["claimed_at_utc"], future_now)
    finished_at = _assert_utc_iso(latest["finished_at_utc"])
    assert finished_at >= claimed_at


def test_latest_delivery_preserves_null_finished_at(ops_api):
    client, sessions = ops_api
    claim_time = datetime(2026, 5, 3, 9, 0, 0)
    with sessions() as db:
        db.add(DailyReviewDelivery(
            delivery_key="c" * 64,
            delivery_day=date(2026, 5, 3),
            status="claimed",
            item_count=1,
            claimed_at=claim_time,
            finished_at=None,
        ))
        db.commit()

    latest = client.get("/api/admin/jobs").json()["latest_delivery"]
    assert latest["status"] == "claimed"
    _assert_utc_iso(latest["claimed_at_utc"], claim_time)
    assert latest["finished_at_utc"] is None
