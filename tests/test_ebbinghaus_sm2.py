"""Tests for Ebbinghaus fixed-step scheduling, optional SM-2 mode, and legacy schema migration."""
import sqlite3
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.app as appmod
from backend import db as database, ebbinghaus, models
from backend.db import Base, get_db
from backend.timeutil import utcnow_naive


@pytest.fixture
def sm2_api(tmp_path):
    engine = create_engine(
        "sqlite:///" + (tmp_path / "sm2.db").as_posix(),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autoflush=False)

    def dependency():
        with sessions() as db:
            yield db

    appmod.app.dependency_overrides[get_db] = dependency
    with TestClient(appmod.app) as client:
        yield client, sessions
    appmod.app.dependency_overrides.pop(get_db, None)
    engine.dispose()


def test_sm2_unit_progression_and_reset():
    # First three remembered reviews with quality=4: 1 -> 6 -> round(6 * EF)
    reps, interval, ef = ebbinghaus.sm2_next(0, 0, 2.5, 4)
    assert (reps, interval, ef) == (1, 1, 2.5)
    reps, interval, ef = ebbinghaus.sm2_next(reps, interval, ef, 4)
    assert (reps, interval, ef) == (2, 6, 2.5)
    reps, interval, ef = ebbinghaus.sm2_next(reps, interval, ef, 5)
    assert reps == 3 and ef == 2.6 and interval == round(6 * 2.6)
    # Forgotten (quality < 3) resets repetitions and interval to 1, lowers EF with floor 1.3
    reps, interval, ef = ebbinghaus.sm2_next(reps, interval, 1.35, 0)
    assert reps == 0 and interval == 1 and ef == 1.3


def test_settings_schedule_mode_validation_and_preservation(sm2_api):
    client, _sessions = sm2_api
    default_settings = client.get("/api/settings").json()
    assert default_settings["schedule_mode"] == "ebbinghaus"
    assert default_settings["ebbinghaus_steps"] == "1,2,4,7,15,30,60"

    assert client.post("/api/settings", json={
        **default_settings, "schedule_mode": "invalid",
    }).status_code == 422

    assert client.post("/api/settings", json={
        **default_settings, "schedule_mode": "sm2",
    }).status_code == 200
    assert client.get("/api/settings").json()["schedule_mode"] == "sm2"

    # Legacy clients posting without schedule_mode preserve the configured mode.
    legacy_payload = {k: v for k, v in default_settings.items() if k != "schedule_mode"}
    assert client.post("/api/settings", json=legacy_payload).status_code == 200
    assert client.get("/api/settings").json()["schedule_mode"] == "sm2"


def test_sm2_review_feedback_api_progression_and_reset(sm2_api):
    client, sessions = sm2_api
    settings = client.get("/api/settings").json()
    assert client.post("/api/settings", json={**settings, "schedule_mode": "sm2"}).status_code == 200

    qid = client.post("/api/questions/import", json={
        "category": "算法", "question_text": "SM-2 测试题", "reference_answer": "动态间隔",
    }).json()["id"]
    with sessions() as db:
        db.add(models.WrongBook(question_id=qid, wrong_count=1, mastery="learning"))
        db.add(models.ReviewSchedule(
            question_id=qid, stage=1, status="pending",
            next_review_at=utcnow_naive() - timedelta(hours=1), review_count=0,
        ))
        db.commit()

    r1 = client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 4}).json()
    assert r1["schedule_mode"] == "sm2"
    assert r1["interval_days"] == 1
    assert r1["stage"] == 2
    assert r1["ease_factor"] == 2.5

    r2 = client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 5}).json()
    assert r2["interval_days"] == 6
    assert r2["stage"] == 3
    assert r2["ease_factor"] == 2.6

    r3 = client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 5}).json()
    assert r3["interval_days"] == round(6 * 2.7)
    assert r3["stage"] == 4

    # Forgotten resets stage=1 and interval=1 while retaining SM-2 mode
    r4 = client.post(f"/api/review/{qid}", json={"remembered": False}).json()
    assert r4["stage"] == 1
    assert r4["interval_days"] == 1
    assert r4["status"] == "pending"

    with sessions() as db:
        rs = db.query(models.ReviewSchedule).filter_by(question_id=qid).one()
        assert rs.next_review_at - rs.last_reviewed_at == timedelta(days=1)


def test_legacy_db_migrates_sm2_columns_idempotently(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy_sm2.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript("""
            CREATE TABLE settings (
                id INTEGER PRIMARY KEY, email VARCHAR(200), push_time VARCHAR(10),
                ebbinghaus_steps TEXT, app_base_url VARCHAR(200)
            );
            INSERT INTO settings VALUES (1, 'u@example.com', '09:00', '1,2,4,7,15,30,60', 'http://localhost:8000');
            CREATE TABLE review_schedule (
                id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL UNIQUE, stage INTEGER,
                next_review_at DATETIME, last_reviewed_at DATETIME, review_count INTEGER, status VARCHAR(20)
            );
            INSERT INTO review_schedule VALUES (1, 10, 2, '2026-01-02 00:00:00', NULL, 1, 'pending');
        """)
        conn.commit()
    finally:
        conn.close()

    engine = create_engine("sqlite:///" + db_path.as_posix())
    monkeypatch.setattr(database, "engine", engine)
    try:
        database.init_db()
        database.init_db()  # idempotent
        with sqlite3.connect(db_path) as check:
            s_cols = {row[1] for row in check.execute("PRAGMA table_info(settings)")}
            r_cols = {row[1] for row in check.execute("PRAGMA table_info(review_schedule)")}
            assert "schedule_mode" in s_cols
            assert {"ease_factor", "interval_days", "schedule_mode", "sm2_repetitions", "version"}.issubset(r_cols)
            assert check.execute("SELECT schedule_mode FROM settings WHERE id=1").fetchone() == ("ebbinghaus",)
            assert check.execute(
                "SELECT ease_factor, interval_days, schedule_mode, sm2_repetitions, version FROM review_schedule WHERE id=1"
            ).fetchone() == (2.5, 0, "ebbinghaus", 0, 0)
    finally:
        engine.dispose()


def test_switching_between_ebbinghaus_and_sm2_resets_algorithm_state_safely(sm2_api):
    """P1-01: Ebbinghaus stage 7 -> SM-2 -> Ebbinghaus must never conflate stage with SM-2 reps."""
    client, sessions = sm2_api
    base_settings = client.get("/api/settings").json()
    qid = client.post("/api/questions/import", json={
        "category": "网络", "question_text": "策略切换题", "reference_answer": "标准答案",
    }).json()["id"]
    with sessions() as db:
        db.add(models.WrongBook(question_id=qid, wrong_count=1, mastery="reviewing"))
        db.add(models.ReviewSchedule(
            question_id=qid, stage=7, status="pending", schedule_mode="ebbinghaus",
            next_review_at=utcnow_naive() - timedelta(hours=1), review_count=6, version=6,
        ))
        db.commit()

    # Switch to SM-2: stage=7 from Ebbinghaus must NOT be interpreted as 6 SM-2 repetitions.
    assert client.post("/api/settings", json={**base_settings, "schedule_mode": "sm2"}).status_code == 200
    r_sm2 = client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 4}).json()
    assert r_sm2["schedule_mode"] == "sm2"
    assert r_sm2["sm2_repetitions"] == 1
    assert r_sm2["interval_days"] == 1
    assert r_sm2["stage"] == 2
    assert r_sm2["status"] == "pending"

    # Build up a high SM-2 streak (stage=5) then switch back to short 2-step Ebbinghaus.
    for _ in range(3):
        client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 5})
    assert client.post("/api/settings", json={
        **base_settings, "schedule_mode": "ebbinghaus", "ebbinghaus_steps": "1,3",
    }).status_code == 200
    r_eb = client.post(f"/api/review/{qid}", json={"remembered": True}).json()
    # Must start from Ebbinghaus stage 1 -> 2 (pending), NOT jump straight to done!
    assert r_eb["schedule_mode"] == "ebbinghaus"
    assert r_eb["stage"] == 2
    assert r_eb["status"] == "pending"

    with sessions() as db:
        rs = db.query(models.ReviewSchedule).filter_by(question_id=qid).one()
        assert rs.review_count == 11  # Cumulative review count preserved across switches.


def test_stale_due_card_cannot_undo_mark_mastered_in_sm2_mode(sm2_api):
    """P1-02: Optimistic lock rejects stale card even when stage & review_count match."""
    client, sessions = sm2_api
    base_settings = client.get("/api/settings").json()
    assert client.post("/api/settings", json={
        **base_settings, "ebbinghaus_steps": "1", "schedule_mode": "sm2",
    }).status_code == 200

    qid = client.post("/api/questions/import", json={
        "category": "并发", "question_text": "并发掌握锁题", "reference_answer": "答案",
    }).json()["id"]
    with sessions() as db:
        db.add(models.WrongBook(question_id=qid, wrong_count=1, mastery="reviewing"))
        db.add(models.ReviewSchedule(
            question_id=qid, stage=2, status="pending", schedule_mode="sm2",
            sm2_repetitions=1, interval_days=1, ease_factor=2.5,
            next_review_at=utcnow_naive() - timedelta(hours=1), review_count=1, version=1,
        ))
        db.commit()

    # Window A reads the due card before Window B marks it mastered.
    due_card = client.get("/api/review/due").json()[0]
    assert due_card["status"] == "pending"
    assert due_card["version"] == 1

    # Window B marks mastered -> stage=len([1])+1=2, review_count=1, status=done, version=2.
    assert client.post(f"/api/wrong-book/{qid}/master").status_code == 200

    # Window A submits stale feedback carrying expected_status/expected_version -> must 409!
    stale = client.post(f"/api/review/{qid}", json={
        "remembered": True,
        "expected_stage": due_card["stage"],
        "expected_review_count": due_card["review_count"],
        "expected_status": due_card["status"],
        "expected_version": due_card["version"],
    })
    assert stale.status_code == 409

    with sessions() as db:
        assert db.query(models.ReviewSchedule).filter_by(question_id=qid).one().status == "done"
        assert db.query(models.WrongBook).filter_by(question_id=qid).one().mastery == "mastered"


def test_sm2_initial_schedule_from_answer_ignores_long_ebbinghaus_steps(sm2_api):
    """P2-04: First wrong answer under SM-2 schedules 1 day, not ebbinghaus_steps[0]."""
    client, sessions = sm2_api
    base_settings = client.get("/api/settings").json()
    assert client.post("/api/settings", json={
        **base_settings, "ebbinghaus_steps": "30,60,90", "schedule_mode": "sm2",
    }).status_code == 200

    qid = client.post("/api/questions/import", json={
        "category": "系统", "question_text": "SM-2 首次建计划", "reference_answer": "核心机制原理",
    }).json()["id"]
    before = utcnow_naive()
    res = client.post("/api/answer", json={"question_id": qid, "user_answer": "完全答错"})
    assert res.status_code == 200 and res.json()["is_correct"] is False

    with sessions() as db:
        rs = db.query(models.ReviewSchedule).filter_by(question_id=qid).one()
        assert rs.schedule_mode == "sm2"
        assert rs.next_review_at <= before + timedelta(days=1, minutes=5)
        assert rs.next_review_at >= before + timedelta(hours=23)


def test_legacy_42e43ba_sm2_upgrade_preserves_state_and_handles_hybrid_idempotently(tmp_path, monkeypatch):
    """P1-02: Upgrading from 42e43ba preserves active SM-2 state, resets ambiguous hybrids, and is idempotent."""
    db_path = tmp_path / "legacy_42e43ba.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript("""
            CREATE TABLE questions (
                id INTEGER PRIMARY KEY, platform VARCHAR(50), category VARCHAR(100),
                tags TEXT, difficulty INTEGER, question_text TEXT NOT NULL,
                reference_answer TEXT, created_at DATETIME, images TEXT, keywords TEXT DEFAULT ''
            );
            INSERT INTO questions (id, platform, category, question_text, reference_answer) VALUES
                (1, 'manual', '算法', 'Q1 真实 SM-2 题', '答案1'),
                (2, 'manual', '算法', 'Q2 混合歧义题', '答案2'),
                (3, 'manual', '算法', 'Q3 艾宾浩斯题', '答案3'),
                (4, 'manual', '算法', 'Q4 未复习 SM-2 题', '答案4');

            CREATE TABLE settings (
                id INTEGER PRIMARY KEY, email VARCHAR(200), push_time VARCHAR(10),
                ebbinghaus_steps TEXT, app_base_url VARCHAR(200),
                schedule_mode VARCHAR(20) DEFAULT 'ebbinghaus'
            );
            INSERT INTO settings VALUES (1, 'u@example.com', '09:00', '1,2,4,7,15,30,60', 'http://localhost:8000', 'sm2');

            CREATE TABLE wrong_book (
                id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL UNIQUE,
                first_wrong_at DATETIME, wrong_count INTEGER, last_user_answer TEXT,
                error_reason TEXT, mastery VARCHAR(20), updated_at DATETIME
            );
            INSERT INTO wrong_book (id, question_id, wrong_count, mastery) VALUES
                (1, 1, 1, 'reviewing'),
                (2, 2, 1, 'reviewing'),
                (3, 3, 1, 'reviewing'),
                (4, 4, 1, 'learning');

            CREATE TABLE review_schedule (
                id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL UNIQUE,
                stage INTEGER, next_review_at DATETIME, last_reviewed_at DATETIME,
                review_count INTEGER, status VARCHAR(20),
                ease_factor FLOAT DEFAULT 2.5, interval_days INTEGER DEFAULT 0
            );
            INSERT INTO review_schedule
                (id, question_id, stage, next_review_at, last_reviewed_at, review_count, status, ease_factor, interval_days)
            VALUES
                (1, 1, 4, '2026-01-01 00:00:00', '2025-12-17 00:00:00', 3, 'pending', 2.5, 15),
                (2, 2, 8, '2026-01-01 00:00:00', '2025-12-30 00:00:00', 7, 'pending', 2.5, 2),
                (3, 3, 5, '2026-01-01 00:00:00', '2025-12-25 00:00:00', 4, 'pending', 2.5, 0),
                (4, 4, 1, '2026-01-01 00:00:00', NULL, 0, 'pending', 2.5, 0);
        """)
        conn.commit()
    finally:
        conn.close()

    engine = create_engine("sqlite:///" + db_path.as_posix(), connect_args={"check_same_thread": False})
    monkeypatch.setattr(database, "engine", engine)
    try:
        database.init_db()
        database.init_db()  # Must be strictly idempotent.

        with sqlite3.connect(db_path) as check:
            rows = check.execute(
                "SELECT question_id, stage, review_count, status, ease_factor, interval_days, "
                "schedule_mode, sm2_repetitions, version "
                "FROM review_schedule ORDER BY question_id"
            ).fetchall()
        assert rows == [
            # Q1: clean SM-2 preserved (reps=stage-1=3, interval=15, EF=2.5)
            (1, 4, 3, "pending", 2.5, 15, "sm2", 3, 0),
            # Q2: ambiguous hybrid conservatively reset while preserving review_count=7
            (2, 1, 7, "pending", 2.5, 0, "sm2", 0, 0),
            # Q3: pure Ebbinghaus row stays ebbinghaus (never conflated with SM-2)
            (3, 5, 4, "pending", 2.5, 0, "ebbinghaus", 0, 0),
            # Q4: unreviewed plan under global sm2 becomes sm2 with reps=0
            (4, 1, 0, "pending", 2.5, 0, "sm2", 0, 0),
        ]

        sessions = sessionmaker(bind=engine, autoflush=False)

        def dependency():
            with sessions() as db:
                yield db

        appmod.app.dependency_overrides[get_db] = dependency
        try:
            with TestClient(appmod.app) as client:
                # Continuing Q1 under SM-2 yields round(15 * 2.5) = 38 days instead of resetting to 1 day.
                r1 = client.post("/api/review/1", json={"remembered": True, "quality": 4})
                assert r1.status_code == 200
                d1 = r1.json()
                assert d1["schedule_mode"] == "sm2"
                assert d1["interval_days"] == 38
                assert d1["sm2_repetitions"] == 4
                assert d1["stage"] == 5
                assert d1["status"] == "pending"

                # Switching back to short Ebbinghaus after upgrade must NOT jump Q1/Q2 straight to done.
                cur_settings = client.get("/api/settings").json()
                assert client.post("/api/settings", json={
                    **cur_settings, "schedule_mode": "ebbinghaus", "ebbinghaus_steps": "1,3",
                }).status_code == 200
                r1_eb = client.post("/api/review/1", json={"remembered": True}).json()
                assert r1_eb["schedule_mode"] == "ebbinghaus"
                assert r1_eb["stage"] == 2
                assert r1_eb["status"] == "pending"
        finally:
            appmod.app.dependency_overrides.pop(get_db, None)
    finally:
        engine.dispose()

