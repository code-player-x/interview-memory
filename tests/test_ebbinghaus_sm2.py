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
            assert {"ease_factor", "interval_days"}.issubset(r_cols)
            assert check.execute("SELECT schedule_mode FROM settings WHERE id=1").fetchone() == ("ebbinghaus",)
            assert check.execute("SELECT ease_factor, interval_days FROM review_schedule WHERE id=1").fetchone() == (2.5, 0)
    finally:
        engine.dispose()
