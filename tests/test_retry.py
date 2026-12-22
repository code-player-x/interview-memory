"""离线验证判题重试的事务、进程竞争、失败退避与历史 pending 回填。"""
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone

import pytest

import backend.db as db_mod
from backend import models, retry
from backend.retry_models import JudgmentRetry
from backend.timeutil import utcnow_naive


@pytest.fixture
def database(cross_backend_db, monkeypatch):
    engine, sessions = cross_backend_db
    url = engine.url.render_as_string(hide_password=False)
    monkeypatch.setattr(retry, "SessionLocal", sessions)
    monkeypatch.setattr(retry, "has_remote_judge", lambda: True)
    yield sessions, url


def pending(database, *, queued=True):
    sessions, _ = database
    day = date.today() - timedelta(days=3)
    with sessions() as db:
        q = models.Question(question_text="question", reference_answer="reference",
                            created_at=datetime.utcnow() - timedelta(days=4))
        db.add(q)
        db.flush()
        sub = models.Submission(question_id=q.id, user_answer="answer", judge_by="pending",
                                submitted_at=datetime.utcnow() - timedelta(days=3))
        db.add(sub)
        db.add(models.Activity(day=day, answered=1, correct=0, wrong=0))
        db.flush()
        if queued:
            retry.enqueue_pending(db, sub, activity_day=day)
            db.query(JudgmentRetry).update({"next_attempt_at": datetime.utcnow() - timedelta(seconds=1)})
        db.commit()
        return sub.id, q.id, day


@pytest.mark.parametrize("correct", [True, False])
def test_retry_updates_original_day_once_without_duplicate_submission(database, monkeypatch, correct):
    sid, qid, day = pending(database)

    async def judge(*_args):
        return correct, "recovered", "wrong reason" if not correct else "", "agent"

    monkeypatch.setattr(retry, "judge", judge)
    assert retry.run_pending_retries() == 1
    assert retry.run_pending_retries() == 0
    with database[0]() as db:
        sub = db.get(models.Submission, sid)
        assert sub.is_correct is correct
        assert sub.judge_by == "agent"
        assert db.query(models.Submission).count() == 1
        assert db.query(JudgmentRetry).count() == 0
        activity = db.get(models.Activity, day)
        assert activity.answered == 1
        assert activity.correct == int(correct)
        assert activity.wrong == int(not correct)
        assert db.query(models.Activity).count() == 1
        assert db.query(models.WrongBook).count() == int(not correct)
        assert db.query(models.ReviewSchedule).count() == int(not correct)


def test_old_pending_is_backfilled_without_recounting(database, monkeypatch):
    sid, _qid, _day = pending(database, queued=False)
    assert retry.run_pending_retries() == 0  # 回填后留出首次重试间隔
    with database[0]() as db:
        queued = db.get(JudgmentRetry, sid)
        assert queued is not None
        assert queued.attempts == 0
        assert db.query(models.Submission).count() == 1
        assert db.query(models.Activity).one().answered == 1


def test_no_remote_configuration_leaves_pending_untouched(database, monkeypatch):
    sid, _qid, _day = pending(database)
    monkeypatch.setattr(retry, "has_remote_judge", lambda: False)

    async def forbidden(*_args):
        pytest.fail("must not call heuristic or a remote service")

    monkeypatch.setattr(retry, "judge", forbidden)
    assert retry.run_pending_retries() == 0
    with database[0]() as db:
        assert db.get(JudgmentRetry, sid).attempts == 0
        assert db.get(models.Submission, sid).judge_by == "pending"


@pytest.mark.parametrize("result", [
    (None, "offline", "judge_error", "pending"), (True, "heuristic", "", "heuristic"),
])
def test_failure_and_heuristic_do_not_resolve_pending(database, monkeypatch, result):
    sid, _qid, _day = pending(database)

    async def judge(*_args):
        return result

    monkeypatch.setattr(retry, "judge", judge)
    before = datetime.utcnow()
    assert retry.run_pending_retries() == 0
    with database[0]() as db:
        row = db.get(JudgmentRetry, sid)
        assert row.attempts == 1
        assert row.claim_token is None
        assert row.lease_until is None
        assert row.next_attempt_at >= before + timedelta(seconds=60)
        assert db.get(models.Submission, sid).is_correct is None
        assert db.query(models.Activity).one().answered == 1


def test_two_processes_only_one_can_claim(database):
    sid, _qid, _day = pending(database)
    env = os.environ.copy()
    env["DATABASE_URL"] = database[1]
    code = (
        "import json; from datetime import datetime; from backend.retry import _claim; "
        f"print(json.dumps(bool(_claim({sid}, datetime.utcnow()))))"
    )
    workers = [subprocess.Popen([sys.executable, "-c", code], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for _ in range(2)]
    results = []
    for worker in workers:
        out, err = worker.communicate(timeout=20)
        assert worker.returncode == 0, err
        results.append(json.loads(out))
    assert sorted(results) == [False, True]


def test_expired_claim_recovers_and_stale_worker_cannot_commit(database):
    sid, _qid, day = pending(database)
    now = datetime.utcnow()
    first = retry._claim(sid, now)
    second = retry._claim(sid, now + timedelta(seconds=retry.LEASE_SECONDS + 1))
    assert first and second and first["token"] != second["token"]
    assert retry._complete(first, (False, "old", "wrong", "agent"), now) is False
    assert retry._complete(second, (True, "new", "", "agent"), now) is True
    assert retry._complete(second, (True, "duplicate", "", "agent"), now) is False
    with database[0]() as db:
        assert db.get(models.Activity, day).correct == 1
        assert db.get(models.Activity, day).wrong == 0


def test_legacy_queue_keeps_first_available_question_snapshot(database):
    sid, qid, _day = pending(database)
    now = datetime.utcnow()
    initial = retry._claim(sid, now)
    with database[0]() as db:
        question = db.get(models.Question, qid)
        question.question_text = "new question"
        question.reference_answer = "new answer"
        db.commit()
    subsequent = retry._claim(sid, now + timedelta(seconds=retry.LEASE_SECONDS + 1))
    assert subsequent["question"] == initial["question"] == "question"
    assert subsequent["reference"] == initial["reference"] == "reference"


@pytest.mark.skipif(
    db_mod.engine.dialect.name != "sqlite",
    reason="SQLite-specific PK reuse behavior",
)
@pytest.mark.parametrize("replace_after_claim", [False, True])
def test_legacy_pending_cannot_grade_a_reused_question_id(database, replace_after_claim):
    sid, qid, day = pending(database, queued=False)
    retry._backfill_pending()
    now = datetime.utcnow() + timedelta(minutes=2)
    claim = retry._claim(sid, now) if replace_after_claim else None
    with database[0]() as db:
        # An older writer deleted the question without cancelling historical submissions.
        db.query(models.Question).filter_by(id=qid).delete()
        replacement = models.Question(question_text="unrelated replacement")
        db.add(replacement)
        db.commit()
        assert replacement.id == qid
    if replace_after_claim:
        assert not retry._complete(claim, (False, "wrong", "bad", "agent"), now)
    else:
        assert retry._claim(sid, now) is None
    with database[0]() as db:
        assert db.get(models.Submission, sid).judge_by == "cancelled"
        assert db.get(JudgmentRetry, sid) is None
        assert db.get(models.Activity, day).wrong == 0
        assert db.query(models.WrongBook).count() == db.query(models.ReviewSchedule).count() == 0


def test_legacy_pending_without_identity_dates_is_cancelled(database):
    sid, qid, _day = pending(database)
    with database[0]() as db:
        db.get(models.Question, qid).created_at = None
        db.commit()
    assert retry._claim(sid, datetime.utcnow()) is None
    with database[0]() as db:
        assert db.get(models.Submission, sid).judge_by == "cancelled"
        assert db.get(JudgmentRetry, sid) is None


def test_failure_during_side_effects_rolls_back_result_and_counters(database, monkeypatch):
    sid, _qid, day = pending(database)
    claim = retry._claim(sid, datetime.utcnow())

    def fail(*_args):
        raise RuntimeError("simulated database error")

    monkeypatch.setattr(retry, "_ensure_review_schedule", fail)
    with pytest.raises(RuntimeError):
        retry._complete(claim, (False, "wrong", "reason", "agent"), datetime.utcnow())
    with database[0]() as db:
        assert db.get(models.Submission, sid).judge_by == "pending"
        assert db.get(models.Activity, day).wrong == 0
        assert db.query(models.WrongBook).count() == 0
        assert db.get(JudgmentRetry, sid).claim_token == claim["token"]


def test_late_wrong_result_preserves_more_recent_mastery(database):
    sid, qid, day = pending(database)
    with database[0]() as db:
        db.add(models.WrongBook(question_id=qid, wrong_count=2, mastery="mastered",
                                last_user_answer="new answer", first_wrong_at=datetime.utcnow(),
                                updated_at=datetime.utcnow()))
        db.commit()
    claim = retry._claim(sid, datetime.utcnow())
    assert retry._complete(claim, (False, "old wrong", "old reason", "agent"), datetime.utcnow())
    with database[0]() as db:
        wrong = db.query(models.WrongBook).one()
        assert wrong.wrong_count == 3
        assert wrong.mastery == "mastered"
        assert wrong.last_user_answer == "new answer"
        assert wrong.first_wrong_at == db.get(models.Submission, sid).submitted_at
        assert db.query(models.ReviewSchedule).count() == 0


def test_submission_and_retry_queue_commit_together(database):
    import backend.app as appmod

    sessions, _ = database
    with sessions() as db:
        question = models.Question(question_text="question", reference_answer="answer")
        db.add(question)
        db.commit()
        appmod._persist_answer_result(db, question, "answer", None, "offline", "judge_error", "pending")
        db.commit()
        submission = db.query(models.Submission).one()
        assert db.get(JudgmentRetry, submission.id) is not None
        assert db.query(models.Activity).one().answered == 1
        assert db.query(models.WrongBook).count() == 0


def test_two_processes_initialize_new_queue_tables(tmp_path):
    env = os.environ.copy()
    env["DATABASE_URL"] = "sqlite:///" + (tmp_path / "startup.db").as_posix()
    code = "from backend.db import init_db; init_db()"
    workers = [subprocess.Popen([sys.executable, "-c", code], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for _ in range(2)]
    for worker in workers:
        _out, err = worker.communicate(timeout=30)
        assert worker.returncode == 0, err


@pytest.mark.parametrize("claimed", [False, True])
def test_deleted_question_terminates_retry_without_losing_history(database, claimed):
    import backend.app as appmod
    sid, qid, day = pending(database)
    claim = retry._claim(sid, datetime.utcnow()) if claimed else None
    with database[0]() as db:
        appmod.delete_question(qid, db)
    if claimed:
        assert not retry._complete(claim, (False, "late", "wrong", "agent"), datetime.utcnow())
    retry._backfill_pending()
    retry._backfill_pending()
    with database[0]() as db:
        assert db.get(models.Submission, sid).judge_by == "cancelled"
        assert db.query(JudgmentRetry).count() == 0
        assert db.query(models.WrongBook).count() == 0
        assert db.query(models.ReviewSchedule).count() == 0
        assert db.get(models.Activity, day).answered == 1
        assert db.get(models.Activity, day).wrong == 0


def test_legacy_orphan_pending_becomes_terminal(database):
    sid, qid, _day = pending(database, queued=False)
    with database[0]() as db:
        db.query(models.Question).filter_by(id=qid).delete()
        db.commit()
    retry._backfill_pending()
    retry._backfill_pending()
    with database[0]() as db:
        assert db.get(models.Submission, sid).judge_by == "cancelled"
        assert db.query(JudgmentRetry).count() == 0


def test_concurrent_delete_and_retry_leave_no_orphan_learning_state(database):
    import backend.app as appmod
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    sid, qid, _day = pending(database)
    claim = retry._claim(sid, datetime.utcnow())
    barrier = Barrier(2)
    def remove():
        barrier.wait(timeout=5)
        with database[0]() as db:
            appmod.delete_question(qid, db)
    def complete():
        barrier.wait(timeout=5)
        return retry._complete(claim, (False, "late", "wrong", "agent"), datetime.utcnow())
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [workers.submit(remove), workers.submit(complete)]
        for result in results:
            result.result(timeout=20)
    with database[0]() as db:
        assert db.get(models.Question, qid) is None
        assert db.get(models.Submission, sid) is not None
        assert db.query(JudgmentRetry).count() == 0
        assert db.query(models.WrongBook).count() == 0
        assert db.query(models.ReviewSchedule).count() == 0


def test_exponential_backoff_sequence_caps_at_60_minutes(database):
    sid, _qid, _day = pending(database)
    expected_delays = [60, 120, 240, 480, 960, 1920, 3600, 3600]
    now = datetime(2026, 1, 1, 12, 0, 0)
    with database[0]() as db:
        db.query(JudgmentRetry).filter_by(submission_id=sid).update(
            {"next_attempt_at": now}
        )
        db.commit()

    for expected_attempt, expected_delay in enumerate(expected_delays, start=1):
        claim = retry._claim(sid, now)
        assert claim is not None
        assert claim["attempts"] == expected_attempt
        retry._defer(claim, now)
        with database[0]() as db:
            row = db.get(JudgmentRetry, sid)
            assert row.attempts == expected_attempt
            assert row.claim_token is None
            assert row.lease_until is None
            assert row.next_attempt_at == now + timedelta(seconds=expected_delay)
        assert retry._claim(sid, now + timedelta(seconds=expected_delay - 1)) is None
        now = now + timedelta(seconds=expected_delay)


def test_remote_judge_turned_off_end_to_end_leaves_pending_without_heuristic(cross_backend_db, monkeypatch):
    import asyncio
    import httpx
    from fastapi.testclient import TestClient
    import backend.app as appmod
    from backend import judge as judge_mod
    from backend.timeutil import utcnow_naive

    class OfflineClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            raise httpx.ConnectError("offline")

        async def __aexit__(self, *args):
            return False

    _engine, sessions = cross_backend_db
    monkeypatch.setattr(retry, "SessionLocal", sessions)
    monkeypatch.setattr(appmod, "init_db", lambda: None)
    monkeypatch.setattr(httpx, "AsyncClient", OfflineClient)

    remote_keys = (
        "AGENT_JUDGE_URL", "AGENT_JUDGE_TOKEN",
        "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL",
    )
    for key in remote_keys:
        monkeypatch.delenv(key, raising=False)

    # Whitespace-only LLM_* / OPENAI_* must not be treated as configured remote judge.
    monkeypatch.setenv("LLM_API_KEY", "   ")
    monkeypatch.setenv("LLM_BASE_URL", " \t ")
    monkeypatch.setenv("LLM_MODEL", "\n ")
    assert retry.has_remote_judge is judge_mod.has_remote_judge
    assert retry.has_remote_judge() is False
    assert asyncio.run(judge_mod._llm_judge("q", "r", "a")) is None

    # Enable AGENT_JUDGE_URL (offline) so /api/answer enqueues a pending submission.
    monkeypatch.setenv("AGENT_JUDGE_URL", "http://agent.example/judge")
    assert retry.has_remote_judge() is True

    def override_get_db():
        with sessions() as db:
            yield db

    appmod.app.dependency_overrides[appmod.get_db] = override_get_db
    try:
        with sessions() as db:
            q = models.Question(
                question_text="什么是 B+ 树索引？",
                reference_answer="B+ 树所有数据存储在叶子节点，叶子节点通过链表顺序连接，适合范围查询",
                created_at=utcnow_naive() - timedelta(days=1),
            )
            db.add(q)
            db.commit()
            qid = q.id

        with TestClient(appmod.app) as client:
            resp = client.post("/api/answer", json={
                "question_id": qid,
                "user_answer": "B+ 树所有数据存储在叶子节点，叶子节点通过链表顺序连接，适合范围查询",
            })
            assert resp.status_code == 200
            body = resp.json()
            sid = body["submission_id"]
            assert body["source"] == "pending"
            assert body["is_correct"] is None

        with sessions() as db:
            db.query(JudgmentRetry).filter_by(submission_id=sid).update(
                {"next_attempt_at": utcnow_naive() - timedelta(seconds=1)}
            )
            db.commit()

        # Turn off remote judge completely and run retries with real has_remote_judge.
        for key in remote_keys:
            monkeypatch.delenv(key, raising=False)
        assert retry.has_remote_judge() is False
        assert retry.run_pending_retries() == 0

        # Whitespace-only LLM_* / OPENAI_* must still keep pending untouched.
        monkeypatch.setenv("LLM_API_KEY", "   ")
        monkeypatch.setenv("LLM_BASE_URL", "   ")
        monkeypatch.setenv("LLM_MODEL", "   ")
        monkeypatch.setenv("OPENAI_API_KEY", "\t")
        monkeypatch.setenv("OPENAI_BASE_URL", "\n")
        monkeypatch.setenv("OPENAI_MODEL", " ")
        assert retry.has_remote_judge() is False
        assert retry.run_pending_retries() == 0

        with sessions() as db:
            queued = db.get(JudgmentRetry, sid)
            sub = db.get(models.Submission, sid)
            assert queued is not None
            assert queued.attempts == 0
            assert sub.judge_by == "pending"
            assert sub.is_correct is None
    finally:
        appmod.app.dependency_overrides.pop(appmod.get_db, None)


@pytest.mark.parametrize("correct", [True, False])
def test_legacy_pending_missing_activity_row_recovers_and_creates_activity(database, monkeypatch, correct):
    sid, _qid, day = pending(database)
    with database[0]() as db:
        db.query(models.Activity).filter_by(day=day).delete()
        db.commit()
        assert db.get(models.Activity, day) is None

    async def judge(*_args):
        return correct, "recovered", "wrong reason" if not correct else "", "agent"

    monkeypatch.setattr(retry, "judge", judge)
    assert retry.run_pending_retries() == 1
    with database[0]() as db:
        sub = db.get(models.Submission, sid)
        assert sub.is_correct is correct
        assert sub.judge_by == "agent"
        assert db.get(JudgmentRetry, sid) is None
        activity = db.get(models.Activity, day)
        assert activity is not None
        assert activity.answered == 1
        assert activity.correct == int(correct)
        assert activity.wrong == int(not correct)


def _local_day_utc_noon(day: date) -> datetime:
    local_tz = datetime.now().astimezone().tzinfo
    return (
        datetime(day.year, day.month, day.day, 12, 0, tzinfo=local_tz)
        .astimezone(timezone.utc)
        .replace(tzinfo=None)
    )


def test_missing_activity_row_with_multiple_pending_submissions_counts_all_answered(database, monkeypatch):
    sessions, _ = database
    day = date.today() - timedelta(days=3)
    noon = _local_day_utc_noon(day)
    with sessions() as db:
        q = models.Question(
            question_text="question",
            reference_answer="reference",
            created_at=noon - timedelta(days=1),
        )
        db.add(q)
        db.flush()
        sub1 = models.Submission(
            question_id=q.id, user_answer="answer-1", judge_by="pending", submitted_at=noon,
        )
        sub2 = models.Submission(
            question_id=q.id, user_answer="answer-2", judge_by="pending",
            submitted_at=noon + timedelta(minutes=1),
        )
        db.add_all([sub1, sub2])
        db.flush()
        retry.enqueue_pending(db, sub1, activity_day=day)
        retry.enqueue_pending(db, sub2, activity_day=day)
        db.query(JudgmentRetry).update({"next_attempt_at": utcnow_naive() - timedelta(seconds=1)})
        db.commit()
        sid1, sid2 = sub1.id, sub2.id
        assert db.get(models.Activity, day) is None

    async def judge(_question, _reference, answer):
        if answer == "answer-1":
            return True, "ok", "", "agent"
        return False, "bad", "wrong reason", "agent"

    monkeypatch.setattr(retry, "judge", judge)
    assert retry.run_pending_retries() == 2
    assert retry.run_pending_retries() == 0

    with sessions() as db:
        assert db.get(models.Submission, sid1).is_correct is True
        assert db.get(models.Submission, sid2).is_correct is False
        assert db.query(JudgmentRetry).count() == 0
        activity = db.get(models.Activity, day)
        assert activity is not None
        assert activity.answered == 2
        assert activity.correct == 1
        assert activity.wrong == 1


@pytest.mark.parametrize("recovered_correct", [True, False])
def test_missing_activity_row_rebuilds_exact_day_totals_without_double_counting(
    database, monkeypatch, recovered_correct,
):
    sessions, _ = database
    day = date.today() - timedelta(days=3)
    noon = _local_day_utc_noon(day)
    other_day_noon = _local_day_utc_noon(day - timedelta(days=1))
    with sessions() as db:
        q = models.Question(
            question_text="question",
            reference_answer="reference",
            created_at=other_day_noon - timedelta(days=1),
        )
        db.add(q)
        db.flush()
        db.add_all([
            models.Submission(
                question_id=q.id, user_answer="other-day", is_correct=True,
                judge_by="agent", submitted_at=other_day_noon,
            ),
            models.Submission(
                question_id=q.id, user_answer="ok", is_correct=True,
                judge_by="agent", submitted_at=noon - timedelta(hours=2),
            ),
            models.Submission(
                question_id=q.id, user_answer="ng", is_correct=False,
                judge_by="agent", submitted_at=noon - timedelta(hours=1),
            ),
        ])
        pending_sub = models.Submission(
            question_id=q.id, user_answer="pending", judge_by="pending", submitted_at=noon,
        )
        db.add(pending_sub)
        db.flush()
        retry.enqueue_pending(db, pending_sub, activity_day=day)
        db.query(JudgmentRetry).update({"next_attempt_at": utcnow_naive() - timedelta(seconds=1)})
        db.commit()
        sid = pending_sub.id
        assert db.get(models.Activity, day) is None

    async def judge(*_args):
        return recovered_correct, "recovered", "" if recovered_correct else "reason", "agent"

    monkeypatch.setattr(retry, "judge", judge)
    assert retry.run_pending_retries() == 1
    assert retry.run_pending_retries() == 0

    with sessions() as db:
        assert db.get(models.Submission, sid).is_correct is recovered_correct
        activity = db.get(models.Activity, day)
        assert activity is not None
        assert activity.answered == 3
        assert activity.correct == 1 + int(recovered_correct)
        assert activity.wrong == 1 + int(not recovered_correct)


@pytest.mark.parametrize("order", ["answer_first", "retry_first"])
def test_missing_activity_with_historical_submissions_and_new_answer_both_orders(
    database, monkeypatch, order,
):
    """P1-03: Missing Activity row with historical correct/wrong/pending + real new answer never undercounts."""
    import backend.app as appmod

    sessions, _ = database
    day = date.today() - timedelta(days=2)
    noon = _local_day_utc_noon(day)
    with sessions() as db:
        q = models.Question(
            question_text="历史与新作答共存题",
            reference_answer="标准答案",
            created_at=noon - timedelta(days=1),
        )
        db.add(q)
        db.flush()
        qid = q.id
        sub_hist_ok = models.Submission(
            question_id=qid, user_answer="ok", is_correct=True, judge_by="agent", submitted_at=noon,
        )
        sub_hist_wrong = models.Submission(
            question_id=qid, user_answer="bad", is_correct=False, judge_by="agent",
            submitted_at=noon + timedelta(minutes=1),
        )
        sub_pending = models.Submission(
            question_id=qid, user_answer="wait", is_correct=None, judge_by="pending",
            submitted_at=noon + timedelta(minutes=2),
        )
        db.add_all([sub_hist_ok, sub_hist_wrong, sub_pending])
        db.flush()
        retry.enqueue_pending(db, sub_pending, activity_day=day)
        db.query(JudgmentRetry).update({"next_attempt_at": utcnow_naive() - timedelta(seconds=1)})
        db.commit()
        pending_id = sub_pending.id
        assert db.get(models.Activity, day) is None

    monkeypatch.setattr(appmod, "utcnow_naive", lambda: noon + timedelta(minutes=3))
    now = utcnow_naive()
    claim = retry._claim(pending_id, now)
    assert claim is not None

    def submit_new_correct():
        with sessions() as db:
            q = db.get(models.Question, qid)
            appmod._persist_answer_result(
                db, q, "new ok", True, "good", "", "agent",
            )
            db.commit()

    def complete_pending_wrong():
        assert retry._complete(claim, (False, "recovered", "reason", "agent"), now) is True

    if order == "answer_first":
        submit_new_correct()
        with sessions() as db:
            mid = db.get(models.Activity, day)
            assert mid is not None
            # 3 historical (1 ok, 1 wrong, 1 pending) + 1 new ok = (4, 2, 1) before pending finishes.
            assert (mid.answered, mid.correct, mid.wrong) == (4, 2, 1)
        complete_pending_wrong()
    else:
        complete_pending_wrong()
        with sessions() as db:
            mid = db.get(models.Activity, day)
            assert mid is not None
            # 3 historical (1 ok, 1 wrong, 1 recovered wrong) = (3, 1, 2) before new answer.
            assert (mid.answered, mid.correct, mid.wrong) == (3, 1, 2)
        submit_new_correct()

    with sessions() as db:
        act = db.get(models.Activity, day)
        assert act is not None
        assert (act.answered, act.correct, act.wrong) == (4, 2, 2)


def test_concurrent_increment_activity_and_pending_recovery_preserve_invariant(database, monkeypatch):
    """P1-03: Real concurrent Submission + pending recovery with historical rows and missing Activity."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import backend.app as appmod

    sessions, _ = database
    day = date.today() - timedelta(days=2)
    noon = _local_day_utc_noon(day)
    with sessions() as db:
        q = models.Question(
            question_text="question",
            reference_answer="reference",
            created_at=noon - timedelta(days=1),
        )
        db.add(q)
        db.flush()
        qid = q.id
        sub_hist_ok = models.Submission(
            question_id=qid, user_answer="hist ok", is_correct=True, judge_by="agent",
            submitted_at=noon,
        )
        sub_hist_wrong = models.Submission(
            question_id=qid, user_answer="hist wrong", is_correct=False, judge_by="agent",
            submitted_at=noon + timedelta(minutes=1),
        )
        sub_pending = models.Submission(
            question_id=qid, user_answer="pending", is_correct=None, judge_by="pending",
            submitted_at=noon + timedelta(minutes=2),
        )
        db.add_all([sub_hist_ok, sub_hist_wrong, sub_pending])
        db.flush()
        retry.enqueue_pending(db, sub_pending, activity_day=day)
        db.query(JudgmentRetry).update({"next_attempt_at": utcnow_naive() - timedelta(seconds=1)})
        db.commit()
        sid = sub_pending.id
        assert db.get(models.Activity, day) is None

    monkeypatch.setattr(appmod, "utcnow_naive", lambda: noon + timedelta(minutes=3))
    now = utcnow_naive()
    claim = retry._claim(sid, now)
    assert claim is not None

    barrier = Barrier(2)

    def new_answer():
        barrier.wait(timeout=5)
        with sessions() as db:
            question = db.get(models.Question, qid)
            appmod._persist_answer_result(db, question, "new ok", True, "good", "", "agent")
            db.commit()

    def recover():
        barrier.wait(timeout=5)
        return retry._complete(claim, (False, "recovered", "wrong", "agent"), now)

    with ThreadPoolExecutor(max_workers=2) as workers:
        f_answer = workers.submit(new_answer)
        f_recover = workers.submit(recover)
        f_answer.result(timeout=20)
        assert f_recover.result(timeout=20) is True

    # Repeated _complete with the same claim must be idempotent and never double-count.
    assert retry._complete(claim, (False, "duplicate", "wrong", "agent"), now) is False

    with sessions() as db:
        activity = db.get(models.Activity, day)
        assert activity is not None
        assert (activity.answered, activity.correct, activity.wrong) == (4, 2, 2)


def test_reconcile_activity_detects_and_repairs_incomplete_rows(database):
    """P1-03: reconcile_activity audits (dry-run) and repairs pre-existing incomplete Activity rows."""
    from backend.learning import reconcile_activity

    sessions, _ = database
    day1 = date.today() - timedelta(days=6)
    day2 = date.today() - timedelta(days=7)
    noon1 = _local_day_utc_noon(day1)
    noon2 = _local_day_utc_noon(day2)
    with sessions() as db:
        q = models.Question(question_text="核对题", reference_answer="答案", created_at=noon2 - timedelta(days=1))
        db.add(q)
        db.flush()
        db.add_all([
            models.Submission(question_id=q.id, user_answer="a", is_correct=True, judge_by="agent", submitted_at=noon1),
            models.Submission(question_id=q.id, user_answer="b", is_correct=False, judge_by="agent", submitted_at=noon1),
            models.Submission(question_id=q.id, user_answer="c", is_correct=True, judge_by="agent", submitted_at=noon1),
            models.Submission(question_id=q.id, user_answer="d", is_correct=None, judge_by="pending", submitted_at=noon2),
        ])
        # Pre-existing under-counted Activity for day1, and completely missing row for day2.
        db.add(models.Activity(day=day1, answered=2, correct=1, wrong=1))
        db.commit()

        preview = reconcile_activity(db, apply=False)
        assert preview["checked_days"] == 2
        assert preview["repaired"] == 0
        assert len(preview["mismatches"]) == 2
        assert (db.get(models.Activity, day1).answered, db.get(models.Activity, day2)) == (2, None)

        repaired = reconcile_activity(db, apply=True)
        db.commit()
        assert repaired["repaired"] == 2
        act1 = db.get(models.Activity, day1)
        act2 = db.get(models.Activity, day2)
        assert (act1.answered, act1.correct, act1.wrong) == (3, 2, 1)
        assert (act2.answered, act2.correct, act2.wrong) == (1, 0, 0)
        assert reconcile_activity(db, apply=False)["mismatches"] == []


def test_repeated_complete_and_run_pending_retries_with_missing_activity_no_duplicate_counts(
    database, monkeypatch,
):
    sessions, _ = database
    day = date.today() - timedelta(days=3)
    noon = _local_day_utc_noon(day)
    with sessions() as db:
        q = models.Question(
            question_text="question",
            reference_answer="reference",
            created_at=noon - timedelta(days=1),
        )
        db.add(q)
        db.flush()
        sub = models.Submission(
            question_id=q.id, user_answer="answer", judge_by="pending", submitted_at=noon,
        )
        db.add(sub)
        db.flush()
        retry.enqueue_pending(db, sub, activity_day=day)
        db.query(JudgmentRetry).update({"next_attempt_at": utcnow_naive() - timedelta(seconds=1)})
        db.commit()
        sid = sub.id

    now = utcnow_naive()
    claim = retry._claim(sid, now)
    assert claim is not None
    assert retry._complete(claim, (True, "recovered", "", "agent"), now) is True
    assert retry._complete(claim, (True, "duplicate", "", "agent"), now) is False

    async def judge(*_args):
        pytest.fail("already completed submission must not be re-judged")

    monkeypatch.setattr(retry, "judge", judge)
    assert retry.run_pending_retries() == 0

    with sessions() as db:
        activity = db.get(models.Activity, day)
        assert activity is not None
        assert activity.answered == 1
        assert activity.correct == 1
        assert activity.wrong == 0


def test_fast_path_update_bumps_under_counted_answered_and_null_submitted_at_guard(database):
    sessions, _ = database
    day1 = date.today() - timedelta(days=4)
    day2 = date.today() - timedelta(days=5)
    noon1 = _local_day_utc_noon(day1)
    with sessions() as db:
        q = models.Question(
            question_text="question",
            reference_answer="reference",
            created_at=noon1 - timedelta(days=3),
        )
        db.add(q)
        db.flush()
        # Case 1: existing activity row already has answered=1, correct=1, wrong=0 from a
        # concurrent new answer; recovering an earlier pending wrong must bump answered to 2.
        sub1 = models.Submission(
            question_id=q.id, user_answer="a1", judge_by="pending", submitted_at=noon1,
        )
        # Case 2: synthetic legacy submission with true SQL NULL submitted_at and missing activity row.
        sub2 = models.Submission(
            question_id=q.id, user_answer="a2", judge_by="pending",
        )
        db.add_all([sub1, sub2])
        db.add(models.Activity(day=day1, answered=1, correct=1, wrong=0))
        db.flush()
        # Explicitly NULL out submitted_at after insert to bypass SQLAlchemy's Python-side default.
        db.query(models.Submission).filter_by(id=sub2.id).update(
            {"submitted_at": None}, synchronize_session=False,
        )
        retry.enqueue_pending(db, sub1, activity_day=day1, judge_input=(q.question_text, q.reference_answer))
        retry.enqueue_pending(db, sub2, activity_day=day2, judge_input=(q.question_text, q.reference_answer))
        db.query(JudgmentRetry).update({"next_attempt_at": utcnow_naive() - timedelta(seconds=1)})
        db.commit()
        sid1, sid2 = sub1.id, sub2.id

    with sessions() as db:
        assert db.get(models.Submission, sid2).submitted_at is None

    now = utcnow_naive()
    claim1 = retry._claim(sid1, now)
    claim2 = retry._claim(sid2, now)
    assert claim1 is not None and claim2 is not None
    assert retry._complete(claim1, (False, "wrong", "err", "agent"), now) is True
    assert retry._complete(claim2, (True, "ok", "", "agent"), now) is True

    with sessions() as db:
        act1 = db.get(models.Activity, day1)
        assert (act1.answered, act1.correct, act1.wrong) == (2, 1, 1)
        act2 = db.get(models.Activity, day2)
        assert (act2.answered, act2.correct, act2.wrong) == (1, 1, 0)


def test_two_workers_recovering_different_same_day_pending_with_missing_activity(database):
    """P1-05: Two concurrent workers completing different pending submissions on the same day with missing Activity."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    sessions, _ = database
    day = date.today() - timedelta(days=3)
    noon = _local_day_utc_noon(day)
    with sessions() as db:
        q = models.Question(
            question_text="双 worker 并发补判题",
            reference_answer="标准答案",
            created_at=noon - timedelta(days=1),
        )
        db.add(q)
        db.flush()
        sub1 = models.Submission(
            question_id=q.id, user_answer="a1", judge_by="pending", submitted_at=noon,
        )
        sub2 = models.Submission(
            question_id=q.id, user_answer="a2", judge_by="pending",
            submitted_at=noon + timedelta(minutes=1),
        )
        db.add_all([sub1, sub2])
        db.flush()
        retry.enqueue_pending(db, sub1, activity_day=day)
        retry.enqueue_pending(db, sub2, activity_day=day)
        db.query(JudgmentRetry).update({"next_attempt_at": utcnow_naive() - timedelta(seconds=1)})
        db.commit()
        sid1, sid2 = sub1.id, sub2.id
        assert db.get(models.Activity, day) is None

    now = utcnow_naive()
    claim1 = retry._claim(sid1, now)
    claim2 = retry._claim(sid2, now)
    assert claim1 is not None and claim2 is not None

    barrier = Barrier(2)

    def complete_one(claim, is_correct):
        barrier.wait(timeout=5)
        return retry._complete(
            claim,
            (is_correct, "ok" if is_correct else "bad", "" if is_correct else "reason", "agent"),
            now,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(complete_one, claim1, True)
        f2 = pool.submit(complete_one, claim2, False)
        assert f1.result(timeout=20) is True
        assert f2.result(timeout=20) is True

    # Replaying either claim keeps counts completely unchanged.
    assert retry._complete(claim1, (True, "replay", "", "agent"), now) is False
    assert retry._complete(claim2, (False, "replay", "reason", "agent"), now) is False

    with sessions() as db:
        act = db.get(models.Activity, day)
        assert act is not None
        assert (act.answered, act.correct, act.wrong) == (2, 1, 1)
        assert act.answered >= act.correct + act.wrong
