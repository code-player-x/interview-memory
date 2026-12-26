"""Second-precision timestamps cannot identify the latest learning action."""
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

import backend.app as app
from backend import db as database, models, retry
from backend.db import Base
from backend.retry_models import JudgmentRetry


NOW = datetime(2026, 3, 2, 10)
INITIAL = NOW - timedelta(days=2)
RETRY_AT = NOW + timedelta(minutes=2)


def test_legacy_wrong_book_migration_keeps_unknown_order_and_existing_values(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}")
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine, autoflush=False))
    original = (
        9, 42, "2026-03-01 10:00:00", 3, "old answer", "reason", "mastered",
        NOW.isoformat(sep=" ", timespec="microseconds"),
    )
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("""
                CREATE TABLE wrong_book (
                    id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL,
                    first_wrong_at DATETIME, wrong_count INTEGER, last_user_answer TEXT,
                    error_reason TEXT, mastery VARCHAR(20), updated_at DATETIME
                )
            """)
            conn.exec_driver_sql("INSERT INTO wrong_book VALUES (?, ?, ?, ?, ?, ?, ?, ?)", original)
            # A real submission with the same timestamp still cannot prove ordering.
            models.Submission.__table__.create(conn)
            conn.execute(models.Submission.__table__.insert(), {
                "id": 17, "question_id": 42, "submitted_at": NOW, "judge_by": "pending",
            })
        for _ in range(2):
            database.init_db()
            columns = inspect(engine).get_columns("wrong_book")
            assert [c["nullable"] for c in columns if c["name"] == "last_submission_id"] == [True]
            with engine.connect() as conn:
                row = conn.exec_driver_sql("""
                    SELECT id, question_id, first_wrong_at, wrong_count, last_user_answer,
                           error_reason, mastery, updated_at, last_submission_id FROM wrong_book
                """).one()
                assert tuple(row) == (*original, None)
    finally:
        engine.dispose()


def _submit(sessions, answer, *, pending=True):
    with sessions() as db:
        question = db.get(models.Question, 1)
        submission_id = app._persist_answer_result(
            db, question, answer, None if pending else False, "",
            "" if pending else answer, "pending" if pending else "agent",
        )
        db.commit()
        return submission_id


@pytest.fixture
def sessions(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    factory = sessionmaker(bind=engine, autoflush=False)
    monkeypatch.setattr(retry, "SessionLocal", factory)
    monkeypatch.setattr(retry, "utcnow_naive", lambda: NOW)
    try:
        Base.metadata.create_all(engine)
        with factory() as db:
            db.add(models.Question(id=1, question_text="Q", reference_answer="R", created_at=INITIAL))
            db.commit()
        monkeypatch.setattr(app, "utcnow_naive", lambda: INITIAL)
        _submit(factory, "original", pending=False)
        # All foreground actions now share a timestamp, as on a seconds-only DB.
        monkeypatch.setattr(app, "utcnow_naive", lambda: NOW)
        yield factory
    finally:
        engine.dispose()


def _complete_wrong(submission_id):
    claim = retry._claim(submission_id, RETRY_AT)
    assert claim is not None
    assert retry._complete(claim, (False, "", claim["answer"], "llm"), RETRY_AT)


def _check_results(sessions, total):
    with sessions() as db:
        assert db.query(JudgmentRetry).count() == 0
        assert db.query(models.Submission).filter_by(is_correct=False).count() == total
        activity = db.query(models.Activity).all()
        assert sum(day.answered for day in activity) == total
        assert sum(day.wrong for day in activity) == total
        wrong = db.query(models.WrongBook).one()
        assert wrong.wrong_count == total
        assert wrong.first_wrong_at == INITIAL
        return wrong, db.query(models.ReviewSchedule).one()


@pytest.mark.parametrize("legacy", [False, True], ids=["known-order", "legacy-unknown-order"])
def test_late_wrong_cannot_undo_newer_mastery(sessions, legacy):
    pending = _submit(sessions, "late")
    with sessions() as db:
        app.mark_mastered(1, db)
        if legacy:
            # The migration cannot reconstruct the order within a second.
            db.query(models.WrongBook).one().last_submission_id = None
            db.commit()
    _complete_wrong(pending)
    wrong, card = _check_results(sessions, 2)
    assert (wrong.mastery, card.status) == ("mastered", "done")
    assert wrong.last_submission_id == (None if legacy else pending)
    assert (wrong.last_user_answer, wrong.error_reason) == ("original", "original")


def test_wrong_submitted_after_mastery_reopens_card(sessions):
    with sessions() as db:
        app.mark_mastered(1, db)
    _complete_wrong(_submit(sessions, "new"))
    wrong, card = _check_results(sessions, 2)
    assert (wrong.mastery, card.status, card.stage) == ("reviewing", "pending", 1)
    assert (wrong.last_user_answer, wrong.error_reason) == ("new", "new")


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["in-order", "reversed"])
def test_latest_wrong_answer_follows_submission_order(sessions, order):
    pending = [_submit(sessions, "first"), _submit(sessions, "second")]
    for index in order:
        _complete_wrong(pending[index])
    wrong, _ = _check_results(sessions, 3)
    assert (wrong.last_user_answer, wrong.error_reason) == ("second", "second")


@pytest.mark.parametrize("pending_first", [True, False], ids=["pending-first", "immediate-first"])
def test_immediate_and_deferred_judgments_share_the_same_order(sessions, pending_first):
    first = _submit(sessions, "first", pending=pending_first)
    second = _submit(sessions, "second", pending=not pending_first)
    _complete_wrong(first if pending_first else second)
    wrong, _ = _check_results(sessions, 3)
    assert (wrong.last_user_answer, wrong.error_reason) == ("second", "second")


def test_late_wrong_cannot_reset_newer_review_feedback(sessions):
    pending = _submit(sessions, "late")
    with sessions() as db:
        feedback = app.review_feedback(1, app.ReviewFeedback(remembered=True), db)
        assert (feedback["status"], feedback["stage"]) == ("pending", 2)
    _complete_wrong(pending)
    wrong, card = _check_results(sessions, 2)
    assert (card.status, card.stage, card.review_count) == ("pending", 2, 1)
    assert card.next_review_at.isoformat() == feedback["next_review_at"]
    assert (wrong.last_user_answer, wrong.error_reason) == ("original", "original")
