"""PostgreSQL-only compatibility tests: legacy schema migration, savepoint recovery,
SM-2 review feedback, and pending judgment retry recovery on real PostgreSQL."""
import os
import re
import uuid
from datetime import date, datetime, timedelta
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

import backend.app as appmod
import backend.db as db_mod
import backend.retry as retry_mod
from backend import models
from backend.db import get_db
from backend.retry_models import JudgmentRetry
from backend.timeutil import utcnow_naive

pytestmark = pytest.mark.skipif(
    db_mod.engine.dialect.name != "postgresql",
    reason="PostgreSQL-only CI verification",
)


def _pg_url_for_schema(url: str, schema: str) -> str:
    parts = urlsplit(url)
    params = parse_qsl(parts.query, keep_blank_values=True)
    search_opt = f"-csearch_path={schema}"
    merged = False
    new_params = []
    for key, value in params:
        if key == "options":
            cleaned = re.sub(r"(?:^|\s)-c\s*search_path=\S+", "", value).strip()
            value = f"{cleaned} {search_opt}".strip() if cleaned else search_opt
            merged = True
        new_params.append((key, value))
    if not merged:
        new_params.append(("options", search_opt))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(new_params), parts.fragment))


@pytest.fixture
def pg_isolated_engine():
    """Create a dedicated PostgreSQL schema and engine for a single test, dropping it on teardown."""
    assert db_mod.engine.dialect.name == "postgresql"
    schema = f"im_compat_{uuid.uuid4().hex[:12]}"
    with db_mod.engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))

    base_url = os.environ.get("TEST_DATABASE_URL", "").strip() or db_mod.DATABASE_URL
    scoped_engine = create_engine(_pg_url_for_schema(base_url, schema), future=True, pool_pre_ping=True)
    assert scoped_engine.dialect.name == "postgresql"
    try:
        yield scoped_engine, schema
    finally:
        scoped_engine.dispose()
        with db_mod.engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))


def test_postgres_legacy_table_migration_dedupe_and_idempotency(pg_isolated_engine, monkeypatch):
    scoped_engine, schema = pg_isolated_engine

    with scoped_engine.begin() as conn:
        assert conn.execute(text("SELECT current_schema()")).scalar() == schema
        # Legacy tables missing newer columns and unique indexes, with duplicate question_id rows.
        conn.execute(text("""
            CREATE TABLE questions (
                id SERIAL PRIMARY KEY,
                platform VARCHAR(50),
                category VARCHAR(100),
                tags TEXT,
                difficulty INTEGER,
                question_text TEXT NOT NULL,
                reference_answer TEXT,
                created_at TIMESTAMP,
                images TEXT
            )
        """))
        conn.execute(text("""
            CREATE TABLE settings (
                id INTEGER PRIMARY KEY,
                email VARCHAR(200),
                push_time VARCHAR(10),
                ebbinghaus_steps TEXT,
                app_base_url VARCHAR(200)
            )
        """))
        conn.execute(text("""
            INSERT INTO settings (id, email, push_time, ebbinghaus_steps, app_base_url)
            VALUES (1, 'pg@example.com', '09:00', '1,2,4,7,15,30,60', 'http://localhost:8000')
        """))
        conn.execute(text("""
            CREATE TABLE wrong_book (
                id SERIAL PRIMARY KEY,
                question_id INTEGER NOT NULL,
                first_wrong_at TIMESTAMP,
                wrong_count INTEGER,
                last_user_answer TEXT,
                error_reason TEXT,
                mastery VARCHAR(20),
                updated_at TIMESTAMP
            )
        """))
        conn.execute(text("""
            INSERT INTO wrong_book
                (id, question_id, first_wrong_at, wrong_count, last_user_answer, error_reason, mastery, updated_at)
            VALUES
                (1, 7, '2026-01-01 00:00:00', 1, '旧答案', '', 'learning', '2026-01-01 00:00:00'),
                (2, 7, '2026-01-02 00:00:00', 2, '新答案', '未覆盖', 'reviewing', '2026-01-02 00:00:00')
        """))
        conn.execute(text("""
            CREATE TABLE review_schedule (
                id SERIAL PRIMARY KEY,
                question_id INTEGER NOT NULL,
                stage INTEGER,
                next_review_at TIMESTAMP,
                last_reviewed_at TIMESTAMP,
                review_count INTEGER,
                status VARCHAR(20)
            )
        """))
        conn.execute(text("""
            INSERT INTO review_schedule
                (id, question_id, stage, next_review_at, last_reviewed_at, review_count, status)
            VALUES
                (1, 7, 2, '2026-01-03 00:00:00', NULL, 1, 'pending'),
                (2, 7, 1, '2026-01-02 00:00:00', NULL, 0, 'pending')
        """))
        conn.execute(text("""
            CREATE TABLE judgment_retries (
                submission_id INTEGER PRIMARY KEY,
                activity_day DATE NOT NULL,
                attempts INTEGER NOT NULL,
                next_attempt_at TIMESTAMP NOT NULL,
                claim_token VARCHAR(32),
                lease_until TIMESTAMP
            )
        """))
        conn.execute(text("""
            INSERT INTO judgment_retries
                (submission_id, activity_day, attempts, next_attempt_at, claim_token, lease_until)
            VALUES
                (7, '2026-01-01', 1, '2026-01-02 00:00:00', NULL, NULL)
        """))

    monkeypatch.setattr(db_mod, "engine", scoped_engine)
    db_mod.init_db()
    db_mod.init_db()  # Must be idempotent on PostgreSQL.

    inspector = inspect(scoped_engine)
    q_cols = {col["name"] for col in inspector.get_columns("questions")}
    s_cols = {col["name"] for col in inspector.get_columns("settings")}
    rs_cols = {col["name"] for col in inspector.get_columns("review_schedule")}
    jr_cols = {col["name"] for col in inspector.get_columns("judgment_retries")}

    assert "keywords" in q_cols
    assert "schedule_mode" in s_cols
    assert {"question_text", "reference_answer"}.issubset(jr_cols)
    assert {"ease_factor", "interval_days", "schedule_mode", "sm2_repetitions", "version"}.issubset(rs_cols)
    # Also ensure every ORM-declared column exists after migration.
    for table_cls, actual_cols in (
        (models.Question, q_cols),
        (models.Settings, s_cols),
        (models.ReviewSchedule, rs_cols),
        (JudgmentRetry, jr_cols),
    ):
        expected_cols = {c.name for c in table_cls.__table__.columns}
        assert expected_cols.issubset(actual_cols)

    for table_name in ("wrong_book", "review_schedule"):
        assert db_mod._has_unique_question_index(table_name) is True
        indexes = inspector.get_indexes(table_name)
        assert any(idx.get("unique") and idx.get("column_names") == ["question_id"] for idx in indexes)

    with scoped_engine.connect() as conn:
        wb_rows = conn.execute(text(
            "SELECT question_id, wrong_count, last_user_answer, error_reason, mastery "
            "FROM wrong_book ORDER BY id"
        )).all()
        assert wb_rows == [(7, 3, "新答案", "未覆盖", "reviewing")]

        rs_rows = conn.execute(text(
            "SELECT question_id, stage, next_review_at, review_count, status, "
            "ease_factor, interval_days, schedule_mode, sm2_repetitions, version "
            "FROM review_schedule ORDER BY id"
        )).all()
        assert rs_rows == [(7, 1, datetime(2026, 1, 2, 0, 0, 0), 1, "pending", 2.5, 0, "ebbinghaus", 0, 0)]

        s_mode = conn.execute(text("SELECT schedule_mode FROM settings WHERE id = 1")).scalar()
        assert s_mode == "ebbinghaus"

        jr_rows = conn.execute(text(
            "SELECT submission_id, attempts, question_text, reference_answer FROM judgment_retries"
        )).all()
        assert jr_rows == [(7, 1, None, None)]


def test_postgres_savepoint_recovery_when_index_already_exists(pg_isolated_engine, monkeypatch):
    """Verify PostgreSQL SAVEPOINT rollback keeps outer transaction alive after concurrent index conflict."""
    scoped_engine, _schema = pg_isolated_engine

    with scoped_engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE wrong_book (
                id SERIAL PRIMARY KEY,
                question_id INTEGER NOT NULL,
                first_wrong_at TIMESTAMP,
                wrong_count INTEGER,
                last_user_answer TEXT,
                error_reason TEXT,
                mastery VARCHAR(20),
                updated_at TIMESTAMP
            )
        """))
        # Pre-create the unique index on wrong_book to simulate a concurrent worker winning the race.
        conn.execute(text(
            "CREATE UNIQUE INDEX uq_wrong_book_question_id ON wrong_book (question_id)"
        ))
        conn.execute(text("""
            CREATE TABLE review_schedule (
                id SERIAL PRIMARY KEY,
                question_id INTEGER NOT NULL,
                stage INTEGER,
                next_review_at TIMESTAMP,
                last_reviewed_at TIMESTAMP,
                review_count INTEGER,
                status VARCHAR(20)
            )
        """))
        conn.execute(text("""
            INSERT INTO review_schedule
                (id, question_id, stage, next_review_at, last_reviewed_at, review_count, status)
            VALUES
                (1, 42, 2, '2026-01-05 00:00:00', NULL, 1, 'pending'),
                (2, 42, 1, '2026-01-04 00:00:00', NULL, 0, 'pending')
        """))

    monkeypatch.setattr(db_mod, "engine", scoped_engine)

    # Simulate TOCTOU race: first check misses wrong_book's index, and DDL collides with existing index
    # inside the savepoint. Without BEGIN/ROLLBACK TO SAVEPOINT, PostgreSQL would abort the outer
    # transaction (InFailedSqlTransaction) and fail before migrating review_schedule.
    real_has_unique = db_mod._has_unique_question_index
    calls = {"wrong_book": 0}

    def racy_has_unique(table_name: str, bind=None) -> bool:
        if table_name == "wrong_book" and calls["wrong_book"] == 0:
            calls["wrong_book"] += 1
            return False
        return real_has_unique(table_name, bind=bind)

    real_text = db_mod.text

    def colliding_text(sql: str):
        if "CREATE UNIQUE INDEX IF NOT EXISTS uq_wrong_book_question_id" in sql:
            return real_text(sql.replace("IF NOT EXISTS ", "", 1))
        return real_text(sql)

    monkeypatch.setattr(db_mod, "_has_unique_question_index", racy_has_unique)
    monkeypatch.setattr(db_mod, "text", colliding_text)

    db_mod._ensure_question_uniqueness()

    assert real_has_unique("wrong_book") is True
    assert real_has_unique("review_schedule") is True
    with scoped_engine.connect() as conn:
        rs_rows = conn.execute(text(
            "SELECT question_id, stage, review_count, status FROM review_schedule"
        )).all()
        assert rs_rows == [(42, 1, 1, "pending")]


def test_postgres_42e43ba_sm2_upgrade_and_same_name_index_collision(pg_isolated_engine, monkeypatch):
    """P1-02 & P1-04 on real PostgreSQL: preserve 42e43ba SM-2 state and reject non-unique index collision."""
    scoped_engine, _schema = pg_isolated_engine
    with scoped_engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE settings (
                id INTEGER PRIMARY KEY, email VARCHAR(200), push_time VARCHAR(10),
                ebbinghaus_steps TEXT, app_base_url VARCHAR(200),
                schedule_mode VARCHAR(20) DEFAULT 'ebbinghaus'
            )
        """))
        conn.execute(text("""
            INSERT INTO settings (id, email, push_time, ebbinghaus_steps, app_base_url, schedule_mode)
            VALUES (1, 'pg@example.com', '09:00', '1,2,4,7,15,30,60', 'http://localhost:8000', 'sm2')
        """))
        conn.execute(text("""
            CREATE TABLE wrong_book (
                id SERIAL PRIMARY KEY, question_id INTEGER NOT NULL UNIQUE,
                first_wrong_at TIMESTAMP, wrong_count INTEGER, last_user_answer TEXT,
                error_reason TEXT, mastery VARCHAR(20), updated_at TIMESTAMP
            )
        """))
        conn.execute(text("""
            CREATE TABLE review_schedule (
                id SERIAL PRIMARY KEY, question_id INTEGER NOT NULL,
                stage INTEGER, next_review_at TIMESTAMP, last_reviewed_at TIMESTAMP,
                review_count INTEGER, status VARCHAR(20),
                ease_factor FLOAT DEFAULT 2.5, interval_days INTEGER DEFAULT 0
            )
        """))
        conn.execute(text("""
            INSERT INTO review_schedule
                (id, question_id, stage, next_review_at, last_reviewed_at, review_count, status, ease_factor, interval_days)
            VALUES
                (1, 5, 4, '2026-01-01 00:00:00', NULL, 3, 'pending', 2.5, 15),
                (2, 5, 4, '2026-01-02 00:00:00', NULL, 3, 'pending', 2.5, 15)
        """))
        # Colliding same-name non-unique index must cause init_db() to fail and roll back dedupe.
        conn.execute(text(
            "CREATE INDEX uq_review_schedule_question_id ON review_schedule (question_id)"
        ))

    monkeypatch.setattr(db_mod, "engine", scoped_engine)
    with pytest.raises(RuntimeError, match="未能建立覆盖全部记录的 question_id 唯一索引"):
        db_mod.init_db()
    with scoped_engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM review_schedule WHERE question_id = 5")).scalar() == 2

    # Drop the conflicting non-unique index, then init_db() twice -> dedupe succeeds and SM-2 state is preserved.
    with scoped_engine.begin() as conn:
        conn.execute(text("DROP INDEX uq_review_schedule_question_id"))
        conn.execute(text("DELETE FROM review_schedule WHERE id = 2"))
    db_mod.init_db()
    db_mod.init_db()
    assert db_mod._has_unique_question_index("review_schedule") is True
    with scoped_engine.connect() as conn:
        row = conn.execute(text(
            "SELECT stage, interval_days, ease_factor, schedule_mode, sm2_repetitions "
            "FROM review_schedule WHERE question_id = 5"
        )).one()
        assert row == (4, 15, 2.5, "sm2", 3)


def test_postgres_sm2_review_feedback_and_pending_retry_recovery(pg_isolated_engine, monkeypatch):
    scoped_engine, _schema = pg_isolated_engine
    monkeypatch.setattr(db_mod, "engine", scoped_engine)
    db_mod.init_db()

    sessions = sessionmaker(bind=scoped_engine, autoflush=False, autocommit=False, future=True)

    def dependency():
        with sessions() as db:
            yield db

    monkeypatch.setenv("SCHEDULER_ENABLED", "0")
    monkeypatch.setattr(appmod, "init_db", lambda: None)
    monkeypatch.setattr(retry_mod, "SessionLocal", sessions)
    appmod.app.dependency_overrides[get_db] = dependency
    previous_scheduler = getattr(appmod.app.state, "scheduler", None)
    try:
        with TestClient(appmod.app) as client:
            # 1. End-to-end SM-2 review feedback on real PostgreSQL
            settings = client.get("/api/settings").json()
            assert client.post("/api/settings", json={**settings, "schedule_mode": "sm2"}).status_code == 200

            qid = client.post("/api/questions/import", json={
                "category": "PostgreSQL",
                "question_text": "解释 PostgreSQL MVCC 机制",
                "reference_answer": "通过元组版本号 xmin/xmax 实现读写不阻塞",
            }).json()["id"]

            wrong_resp = client.post("/api/answer", json={
                "question_id": qid,
                "user_answer": "不太清楚",
            })
            assert wrong_resp.status_code == 200
            assert wrong_resp.json()["is_correct"] is False

            r1 = client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 4})
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["schedule_mode"] == "sm2"
            assert d1["interval_days"] == 1
            assert d1["stage"] == 2
            assert d1["ease_factor"] == 2.5

            r2 = client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 5})
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["interval_days"] == 6
            assert d2["stage"] == 3
            assert d2["ease_factor"] == 2.6

            r3 = client.post(f"/api/review/{qid}", json={"remembered": True, "quality": 5})
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["interval_days"] == round(6 * 2.7)
            assert d3["stage"] == 4

            # Stale expected_version must be rejected with 409
            stale = client.post(f"/api/review/{qid}", json={"remembered": True, "expected_version": 0})
            assert stale.status_code == 409

            # Forgotten resets stage=1, interval=1, sm2_repetitions=0
            r4 = client.post(f"/api/review/{qid}", json={"remembered": False})
            assert r4.status_code == 200
            d4 = r4.json()
            assert d4["stage"] == 1
            assert d4["interval_days"] == 1
            assert d4["status"] == "pending"

            with sessions() as db:
                assert db.get_bind().dialect.name == "postgresql"
                rs = db.query(models.ReviewSchedule).filter_by(question_id=qid).one()
                assert rs.schedule_mode == "sm2"
                assert rs.sm2_repetitions == 0
                assert rs.interval_days == 1
                assert rs.version == 4
                assert rs.next_review_at - rs.last_reviewed_at == timedelta(days=1)

            # 2. End-to-end pending judgment retry recovery on real PostgreSQL (with SELECT FOR UPDATE)
            now = utcnow_naive()
            activity_day = date(2026, 5, 1)
            with sessions() as db:
                assert db.get_bind().dialect.name == "postgresql"
                q_retry = models.Question(
                    category="PostgreSQL",
                    question_text="PostgreSQL WAL 的作用是什么？",
                    reference_answer="预写日志保障崩溃恢复与持久性",
                    created_at=now - timedelta(minutes=10),
                )
                db.add(q_retry)
                db.flush()
                q_retry_id = q_retry.id

                sub = models.Submission(
                    question_id=q_retry_id,
                    user_answer="用于加速查询",
                    is_correct=None,
                    judge_by="pending",
                    explanation="",
                    submitted_at=now - timedelta(minutes=5),
                )
                db.add(sub)
                db.flush()
                sub_id = sub.id

                db.add(models.Activity(day=activity_day, answered=1, correct=0, wrong=0))
                db.add(JudgmentRetry(
                    submission_id=sub_id,
                    activity_day=activity_day,
                    question_text=q_retry.question_text,
                    reference_answer=q_retry.reference_answer,
                    attempts=0,
                    next_attempt_at=now - timedelta(seconds=10),
                ))
                db.commit()

            async def fake_remote_judge(_question, _reference, _answer):
                return False, "未命中 WAL 持久性与崩溃恢复要点", "概念混淆", "llm"

            monkeypatch.setattr(retry_mod, "has_remote_judge", lambda: True)
            monkeypatch.setattr(retry_mod, "judge", fake_remote_judge)

            completed = retry_mod.run_pending_retries()
            assert completed == 1

            with sessions() as db:
                assert db.get_bind().dialect.name == "postgresql"
                recovered = db.get(models.Submission, sub_id)
                assert recovered is not None
                assert recovered.is_correct is False
                assert recovered.judge_by == "llm"
                assert recovered.explanation == "未命中 WAL 持久性与崩溃恢复要点"

                assert db.get(JudgmentRetry, sub_id) is None

                act = db.get(models.Activity, activity_day)
                assert act is not None
                assert (act.answered, act.correct, act.wrong) == (1, 0, 1)

                wb = db.query(models.WrongBook).filter_by(question_id=q_retry_id).one()
                assert wb.wrong_count == 1
                assert wb.error_reason == "概念混淆"

                rs_retry = db.query(models.ReviewSchedule).filter_by(question_id=q_retry_id).one()
                assert rs_retry.status == "pending"

            # 3. Missing Activity rebuild on real PostgreSQL when historical correct + pending
            #    coexist and a new answer arrives before pending recovery.
            missing_day = date(2026, 5, 2)
            from backend.timeutil import local_day_utc_bounds
            day_start, _day_end = local_day_utc_bounds(missing_day)
            noon_utc = day_start + timedelta(hours=12)
            with sessions() as db:
                q_miss = models.Question(
                    category="PostgreSQL",
                    question_text="PostgreSQL Activity 重建验证题",
                    reference_answer="提交聚合一致性",
                    created_at=noon_utc - timedelta(days=1),
                )
                db.add(q_miss)
                db.flush()
                q_miss_id = q_miss.id
                db.add(models.Submission(
                    question_id=q_miss_id, user_answer="ok", is_correct=True,
                    judge_by="agent", submitted_at=noon_utc,
                ))
                sub_p = models.Submission(
                    question_id=q_miss_id, user_answer="pending", is_correct=None,
                    judge_by="pending", submitted_at=noon_utc + timedelta(minutes=1),
                )
                db.add(sub_p)
                db.flush()
                sub_p_id = sub_p.id
                db.add(JudgmentRetry(
                    submission_id=sub_p_id,
                    activity_day=missing_day,
                    question_text=q_miss.question_text,
                    reference_answer=q_miss.reference_answer,
                    attempts=0,
                    next_attempt_at=now - timedelta(seconds=10),
                ))
                db.commit()
                assert db.get(models.Activity, missing_day) is None

            monkeypatch.setattr(appmod, "utcnow_naive", lambda: noon_utc + timedelta(minutes=2))
            with sessions() as db:
                q_obj = db.get(models.Question, q_miss_id)
                appmod._persist_answer_result(db, q_obj, "new ok", True, "good", "", "agent")
                db.commit()
                mid_act = db.get(models.Activity, missing_day)
                assert mid_act is not None
                assert (mid_act.answered, mid_act.correct, mid_act.wrong) == (3, 2, 0)

            assert retry_mod.run_pending_retries() == 1
            with sessions() as db:
                final_act = db.get(models.Activity, missing_day)
                assert (final_act.answered, final_act.correct, final_act.wrong) == (3, 2, 1)
    finally:
        appmod.app.state.scheduler = previous_scheduler
        appmod.app.dependency_overrides.pop(get_db, None)


def test_postgres_empty_corpus_concurrent_replace_never_duplicates(pg_isolated_engine, tmp_path, monkeypatch):
    """P2-02 on real PostgreSQL: pg_advisory_xact_lock serializes two concurrent empty-table imports."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from scripts import import_questions_v2 as importer

    scoped_engine, _schema = pg_isolated_engine
    monkeypatch.setattr(db_mod, "engine", scoped_engine)
    db_mod.init_db()
    sessions = sessionmaker(bind=scoped_engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(db_mod, "SessionLocal", sessions)
    monkeypatch.setattr(db_mod, "init_db", lambda: None)

    incoming = [
        {
            "platform": "questions_v2",
            "category": "PostgreSQL",
            "tags": "PostgreSQL",
            "difficulty": 2,
            "question_text": f"PG 空库并发题-{i}",
            "reference_answer": "标准答案",
            "keywords": "并发锁",
        }
        for i in range(6)
    ]
    monkeypatch.setattr(importer, "load_questions", lambda *a, **k: iter(incoming))

    barrier = threading.Barrier(2, timeout=10)

    def _run_replace():
        barrier.wait()
        return importer.import_questions(tmp_path, replace=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_replace)
        f2 = pool.submit(_run_replace)
        assert f1.result(timeout=20) == (6, 6, 0)
        assert f2.result(timeout=20) == (6, 6, 0)

    with sessions() as db:
        assert db.get_bind().dialect.name == "postgresql"
        rows = db.query(models.Question).order_by(models.Question.id).all()
        assert len(rows) == 6
        assert len({r.question_text for r in rows}) == 6

    # Also verify concurrent incremental imports (replace=False) on an empty table do not duplicate.
    with sessions() as db:
        db.query(models.Question).delete()
        db.commit()

    barrier2 = threading.Barrier(2, timeout=10)

    def _run_incremental():
        barrier2.wait()
        return importer.import_questions(tmp_path, replace=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_incremental)
        f2 = pool.submit(_run_incremental)
        results = sorted([f1.result(timeout=20), f2.result(timeout=20)])
        assert results == [(6, 0, 6), (6, 6, 0)]

    with sessions() as db:
        rows = db.query(models.Question).all()
        assert len(rows) == 6

