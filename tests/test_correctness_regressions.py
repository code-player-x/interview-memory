"""Regression tests for Step 1 correctness and cross-backend (SQLite/PostgreSQL) fixes."""
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

import backend.app as appmod
from backend import models
from backend.db import Base, get_db
from backend.timeutil import utcnow_naive


@pytest.fixture
def isolated_api(tmp_path):
    engine = create_engine(
        "sqlite:///" + (tmp_path / "correctness.db").as_posix(),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autoflush=False)

    def dependency():
        with sessions() as db:
            yield db

    appmod.app.dependency_overrides[get_db] = dependency
    with TestClient(appmod.app) as client:
        yield client, sessions, engine
    appmod.app.dependency_overrides.pop(get_db, None)
    engine.dispose()


def test_random_question_skips_orphaned_due_review_schedule(isolated_api):
    client, sessions, _engine = isolated_api
    qid = client.post("/api/questions/import", json={
        "category": "测试", "question_text": "有效题目", "reference_answer": "答案",
    }).json()["id"]
    with sessions() as db:
        # Simulate a legacy orphaned review_schedule row pointing to a deleted question ID.
        db.add(models.ReviewSchedule(
            question_id=999999, stage=1, status="pending",
            next_review_at=utcnow_naive() - timedelta(days=1), review_count=0,
        ))
        db.commit()
    res = client.get("/api/questions/random")
    assert res.status_code == 200
    assert res.json()["id"] == qid


def test_review_feedback_updates_schedule_once_with_exact_interval(isolated_api):
    client, sessions, engine = isolated_api
    qid = client.post("/api/questions/import", json={
        "category": "并发", "question_text": "单次更新校验", "reference_answer": "标准答案",
    }).json()["id"]
    with sessions() as db:
        db.add(models.WrongBook(question_id=qid, wrong_count=1, mastery="learning"))
        db.add(models.ReviewSchedule(
            question_id=qid, stage=1, status="pending",
            next_review_at=utcnow_naive() - timedelta(hours=1), review_count=0,
        ))
        db.commit()

    schedule_updates = []

    def listener(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.lstrip().upper().startswith("UPDATE REVIEW_SCHEDULE"):
            schedule_updates.append(statement)

    event.listen(engine, "before_cursor_execute", listener)
    try:
        res = client.post(f"/api/review/{qid}", json={"remembered": True})
    finally:
        event.remove(engine, "before_cursor_execute", listener)

    assert res.status_code == 200
    assert len(schedule_updates) == 1
    with sessions() as db:
        rs = db.query(models.ReviewSchedule).filter_by(question_id=qid).one()
        assert rs.stage == 2
        assert rs.next_review_at - rs.last_reviewed_at == timedelta(days=2)


def test_rename_category_deduplicates_existing_target_meta_and_handles_noop(isolated_api):
    client, sessions, _engine = isolated_api
    client.post("/api/questions/import", json={"category": "旧名", "question_text": "题1"})
    client.post("/api/categories/meta", json={"name": "旧名", "icon": "🅰️", "description": "旧描述"})
    client.post("/api/categories/meta", json={"name": "新名", "icon": "🅱️", "description": "新描述"})

    assert client.post("/api/categories/rename", json={"old_name": "旧名", "new_name": "旧名"}).status_code == 200
    assert client.post("/api/categories/rename", json={"old_name": "旧名", "new_name": "新名"}).status_code == 200

    with sessions() as db:
        metas = db.query(models.CategoryMeta).filter_by(name="新名").all()
        assert len(metas) == 1
        assert metas[0].icon == "🅱️"
        assert db.query(models.CategoryMeta).filter_by(name="旧名").count() == 0
        assert db.query(models.Question).filter_by(category="新名").count() == 1


def test_create_todo_handles_legacy_null_order_no(isolated_api):
    client, sessions, _engine = isolated_api
    with sessions() as db:
        db.add(models.Todo(title="旧待办1", order_no=5, done=False, deleted=False))
        db.add(models.Todo(title="旧待办NULL", order_no=None, done=False, deleted=False))
        db.commit()
    created = client.post("/api/todos", json={"title": "新待办"}).json()
    assert created["order_no"] == 6


def test_wrong_book_orders_legacy_null_wrong_count_last(isolated_api):
    client, sessions, _engine = isolated_api
    q1 = client.post("/api/questions/import", json={"category": "测试", "question_text": "空次数"}).json()["id"]
    q2 = client.post("/api/questions/import", json={"category": "测试", "question_text": "三次错"}).json()["id"]
    with sessions() as db:
        db.add(models.WrongBook(question_id=q1, wrong_count=None, mastery="learning"))
        db.add(models.WrongBook(question_id=q2, wrong_count=3, mastery="reviewing"))
        db.commit()
    rows = client.get("/api/wrong-book").json()
    assert [row["question_id"] for row in rows] == [q2, q1]


def test_rename_category_preserves_meta_under_case_insensitive_same_row(isolated_api, monkeypatch):
    """P2-06: Case-only rename on case-insensitive collations (e.g. MySQL) must not delete CategoryMeta."""
    client, sessions, _engine = isolated_api
    client.post("/api/questions/import", json={"category": "Java", "question_text": "JVM 基础"})
    client.post("/api/categories/meta", json={"name": "Java", "icon": "☕", "description": "Java 描述"})

    # Simulate case-insensitive match returning the same CategoryMeta row on second query.
    with sessions() as db:
        meta = db.query(models.CategoryMeta).filter_by(name="Java").one()
        orig_query = db.query

        class SameRowQuery:
            def __init__(self, inner):
                self._inner = inner

            def filter(self, *args, **kwargs):
                return self

            def first(self):
                return meta

        def fake_query(*entities, **kwargs):
            if entities == (models.CategoryMeta,):
                return SameRowQuery(orig_query(*entities, **kwargs))
            return orig_query(*entities, **kwargs)

        monkeypatch.setattr(db, "query", fake_query)
        appmod.rename_category({"old_name": "Java", "new_name": "JAVA"}, db)

    with sessions() as db:
        row = db.query(models.CategoryMeta).one()
        assert row.name == "JAVA"
        assert row.icon == "☕"


def test_pdf_export_supports_filters_and_direct_binary_download(isolated_api, monkeypatch):
    """P2-10 & P3-01: Filtered PDF export renders only matching questions, supports empty filters, and isolates downloads."""
    client, sessions, _engine = isolated_api
    q1 = client.post("/api/questions/import", json={
        "category": "Redis", "question_text": "REDIS_REVIEWING_Q1", "reference_answer": "Redis 复习答案",
    }).json()["id"]
    q2 = client.post("/api/questions/import", json={
        "category": "Redis", "question_text": "REDIS_MASTERED_Q2", "reference_answer": "Redis 已掌握答案",
    }).json()["id"]
    q3 = client.post("/api/questions/import", json={
        "category": "MySQL", "question_text": "MYSQL_REVIEWING_Q3", "reference_answer": "MySQL 复习答案",
    }).json()["id"]
    with sessions() as db:
        db.add_all([
            models.WrongBook(
                question_id=q1, wrong_count=3, mastery="reviewing",
                last_user_answer="错1", error_reason="缓存击穿",
            ),
            models.WrongBook(
                question_id=q2, wrong_count=2, mastery="mastered",
                last_user_answer="错2", error_reason="缓存穿透",
            ),
            models.WrongBook(
                question_id=q3, wrong_count=1, mastery="reviewing",
                last_user_answer="错3", error_reason="索引失效",
            ),
        ])
        db.commit()

    rendered_batches: list[list[str]] = []
    real_pdf_cls = appmod.PDF

    class RecordingPDF(real_pdf_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._captured: list[str] = []
            rendered_batches.append(self._captured)

        def cell(self, *args, **kwargs):
            text_val = kwargs.get("text") if "text" in kwargs else (args[2] if len(args) > 2 else "")
            if text_val:
                self._captured.append(str(text_val))
            return super().cell(*args, **kwargs)

        def multi_cell(self, *args, **kwargs):
            text_val = kwargs.get("text") if "text" in kwargs else (args[2] if len(args) > 2 else "")
            if text_val:
                self._captured.append(str(text_val))
            return super().multi_cell(*args, **kwargs)

    monkeypatch.setattr(appmod, "PDF", RecordingPDF)

    # 1) Category + only_reviewing filter returns only REDIS_REVIEWING_Q1.
    r_redis_rev = client.get("/api/wrong-book/export-pdf", params={
        "category": "Redis", "only_reviewing": "true", "download": "true",
    })
    assert r_redis_rev.status_code == 200
    assert r_redis_rev.headers["content-type"] == "application/pdf"
    assert "no-store" in r_redis_rev.headers.get("cache-control", "")
    assert r_redis_rev.content.startswith(b"%PDF")
    batch1 = "\n".join(rendered_batches[-1])
    assert "REDIS_REVIEWING_Q1" in batch1
    assert "REDIS_MASTERED_Q2" not in batch1
    assert "MYSQL_REVIEWING_Q3" not in batch1

    # 2) Category without only_reviewing includes both Redis reviewing & mastered, excludes MySQL.
    r_redis_all = client.get("/api/wrong-book/export-pdf", params={
        "category": "Redis", "only_reviewing": "false", "download": "true",
    })
    assert r_redis_all.status_code == 200 and r_redis_all.content.startswith(b"%PDF")
    batch2 = "\n".join(rendered_batches[-1])
    assert "REDIS_REVIEWING_Q1" in batch2
    assert "REDIS_MASTERED_Q2" in batch2
    assert "MYSQL_REVIEWING_Q3" not in batch2

    # 3) error_reason filter isolates MYSQL_REVIEWING_Q3 and differs from Redis PDF payload.
    r_mysql = client.get("/api/wrong-book/export-pdf", params={
        "error_reason": "索引失效", "download": "true",
    })
    assert r_mysql.status_code == 200 and r_mysql.content.startswith(b"%PDF")
    batch3 = "\n".join(rendered_batches[-1])
    assert "MYSQL_REVIEWING_Q3" in batch3
    assert "REDIS_REVIEWING_Q1" not in batch3
    assert r_mysql.content != r_redis_rev.content

    # 4) Empty filter renders zero questions in both binary and JSON modes.
    r_empty_bin = client.get("/api/wrong-book/export-pdf", params={
        "category": "不存在的分类", "download": "true",
    })
    assert r_empty_bin.status_code == 200 and r_empty_bin.content.startswith(b"%PDF")
    batch4 = "\n".join(rendered_batches[-1])
    assert "第 1 题" not in batch4
    assert "REDIS_REVIEWING_Q1" not in batch4
    assert "MYSQL_REVIEWING_Q3" not in batch4

    r_empty_json = client.get("/api/wrong-book/export-pdf", params={"category": "不存在的分类"})
    assert r_empty_json.status_code == 200
    assert r_empty_json.json()["count"] == 0


def test_random_question_dialect_uses_rand_on_mysql_and_random_elsewhere():
    """P2-05: Dialect helper selects rand() for MySQL and random() for SQLite/PostgreSQL."""
    from unittest.mock import MagicMock
    from sqlalchemy.dialects import mysql, postgresql, sqlite

    for name, dialect_cls, expected in [
        ("mysql", mysql.dialect, "rand()"),
        ("postgresql", postgresql.dialect, "random()"),
        ("sqlite", sqlite.dialect, "random()"),
    ]:
        session = MagicMock()
        session.get_bind.return_value.dialect.name = name
        compiled = str(appmod._random_order(session).compile(dialect=dialect_cls()))
        assert compiled.lower() == expected


def test_sqlite_same_name_non_unique_and_partial_indexes_fail_and_rollback_dedupe(tmp_path, monkeypatch):
    """P1-04: IF NOT EXISTS skipping a colliding non-unique or partial index must fail and roll back dedupe."""
    import sqlite3
    from backend import db as database

    for label, index_ddl in [
        ("non_unique", "CREATE INDEX uq_review_schedule_question_id ON review_schedule (question_id)"),
        (
            "partial_unique",
            "CREATE UNIQUE INDEX uq_review_schedule_question_id ON review_schedule (question_id) "
            "WHERE status = 'pending'",
        ),
    ]:
        db_path = tmp_path / f"conflict_{label}.db"
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(f"""
                CREATE TABLE wrong_book (
                    id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL,
                    first_wrong_at DATETIME, wrong_count INTEGER, last_user_answer TEXT,
                    error_reason TEXT, mastery VARCHAR(20), updated_at DATETIME
                );
                CREATE UNIQUE INDEX uq_wrong_book_question_id ON wrong_book (question_id);
                CREATE TABLE review_schedule (
                    id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL,
                    stage INTEGER, next_review_at DATETIME, last_reviewed_at DATETIME,
                    review_count INTEGER, status VARCHAR(20)
                );
                INSERT INTO review_schedule
                    (id, question_id, stage, next_review_at, last_reviewed_at, review_count, status)
                VALUES
                    (1, 9, 2, '2026-01-03 00:00:00', NULL, 1, 'pending'),
                    (2, 9, 1, '2026-01-02 00:00:00', NULL, 0, 'done');
                {index_ddl};
            """)
            conn.commit()
        finally:
            conn.close()

        eng = create_engine("sqlite:///" + db_path.as_posix())
        monkeypatch.setattr(database, "engine", eng)
        try:
            assert database._has_unique_question_index("review_schedule") is False
            with pytest.raises(RuntimeError, match="未能建立覆盖全部记录的 question_id 唯一索引"):
                database.init_db()
            # Deduplication must have been rolled back intact!
            with sqlite3.connect(db_path) as check:
                count = check.execute("SELECT COUNT(*) FROM review_schedule WHERE question_id=9").fetchone()[0]
            assert count == 2
        finally:
            eng.dispose()

