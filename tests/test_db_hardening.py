"""SQLite 启动兼容性与历史 schema 迁移回归测试。"""
import json
import os
import sqlite3
import subprocess
import sys


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_mysql_idempotency_response_type_and_legacy_widening(monkeypatch):
    from unittest.mock import MagicMock
    from sqlalchemy.dialects import mysql
    from backend import db
    from backend.idempotency import AnswerRequest

    assert AnswerRequest.response.type.compile(dialect=mysql.dialect()) == "LONGTEXT"
    engine = MagicMock()
    engine.dialect.name = "mysql"
    inspector = MagicMock()
    inspector.get_columns.side_effect = [
        [{"name": "response", "type": mysql.TEXT()}],
        [{"name": "response", "type": mysql.LONGTEXT()}],
    ]
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "inspect", lambda _engine: inspector)
    db._ensure_mysql_answer_response_capacity()
    db._ensure_mysql_answer_response_capacity()
    execute = engine.begin.return_value.__enter__.return_value.execute
    execute.assert_called_once()
    assert str(execute.call_args.args[0]) == "ALTER TABLE answer_requests MODIFY COLUMN response LONGTEXT NULL"


def _init_database_in_child(db_path):
    """隔离导入 backend.db，因为它在模块加载时读取 DATABASE_URL。"""
    code = """
import json
from backend.db import engine, init_db

init_db()
with engine.connect() as connection:
    print(json.dumps({
        'journal_mode': connection.exec_driver_sql('PRAGMA journal_mode').scalar(),
        'busy_timeout': connection.exec_driver_sql('PRAGMA busy_timeout').scalar(),
    }))
engine.dispose()
"""
    env = os.environ.copy()
    env["DATABASE_URL"] = "sqlite:///" + str(db_path).replace(os.sep, "/")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_file_sqlite_url_creates_parent_and_enables_wal_and_busy_timeout(tmp_path):
    db_path = tmp_path / "nested" / "database" / "interview_memory.db"
    result = _init_database_in_child(db_path)
    assert db_path.exists()
    assert result["journal_mode"].lower() == "wal"
    assert result["busy_timeout"] == 30000


def test_memory_sqlite_keeps_memory_journal_mode_while_using_busy_timeout():
    code = """
import json
from backend.db import engine, init_db

init_db()
with engine.connect() as connection:
    print(json.dumps({
        'journal_mode': connection.exec_driver_sql('PRAGMA journal_mode').scalar(),
        'busy_timeout': connection.exec_driver_sql('PRAGMA busy_timeout').scalar(),
    }))
engine.dispose()
"""
    env = os.environ.copy()
    env["DATABASE_URL"] = "sqlite:///:memory:"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    probe = json.loads(result.stdout)
    assert probe["journal_mode"].lower() == "memory"
    assert probe["busy_timeout"] == 30000


def test_legacy_sqlite_is_migrated_without_losing_duplicate_learning_counts(tmp_path):
    db_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(db_path)
    try:
        # 模拟早期库：questions 尚无 keywords，且并发首错曾留下同题重复行。
        connection.executescript(
            """
            CREATE TABLE questions (
                id INTEGER PRIMARY KEY, platform VARCHAR(50), category VARCHAR(100), tags TEXT,
                difficulty INTEGER, question_text TEXT NOT NULL, reference_answer TEXT,
                created_at DATETIME, images TEXT
            );
            CREATE TABLE wrong_book (
                id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL, first_wrong_at DATETIME,
                wrong_count INTEGER, last_user_answer TEXT, error_reason TEXT,
                mastery VARCHAR(20), updated_at DATETIME
            );
            CREATE TABLE review_schedule (
                id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL, stage INTEGER,
                next_review_at DATETIME, last_reviewed_at DATETIME, review_count INTEGER,
                status VARCHAR(20)
            );
            CREATE TABLE judgment_retries (
                submission_id INTEGER PRIMARY KEY, activity_day DATE NOT NULL, attempts INTEGER NOT NULL,
                next_attempt_at DATETIME NOT NULL, claim_token VARCHAR(32), lease_until DATETIME
            );
            INSERT INTO judgment_retries VALUES (7, '2026-01-01', 1, '2026-01-02', NULL, NULL);
            """
        )
        connection.execute(
            "INSERT INTO wrong_book VALUES (1, 7, '2026-01-01 00:00:00', 1, '旧答案', '', 'learning', '2026-01-01 00:00:00')"
        )
        connection.execute(
            "INSERT INTO wrong_book VALUES (2, 7, '2026-01-02 00:00:00', 2, '新答案', '未覆盖', 'reviewing', '2026-01-02 00:00:00')"
        )
        connection.execute(
            "INSERT INTO review_schedule VALUES (1, 7, 2, '2026-01-03 00:00:00', NULL, 1, 'pending')"
        )
        connection.execute(
            "INSERT INTO review_schedule VALUES (2, 7, 1, '2026-01-02 00:00:00', NULL, 0, 'pending')"
        )
        connection.commit()
    finally:
        connection.close()

    _init_database_in_child(db_path)

    # A second process starting on the already migrated file must preserve rows and counts.
    _init_database_in_child(db_path)

    connection = sqlite3.connect(db_path)
    try:
        question_columns = {row[1] for row in connection.execute("PRAGMA table_info(questions)")}
        assert "keywords" in question_columns
        assert connection.execute(
            "SELECT submission_id, attempts, question_text, reference_answer FROM judgment_retries"
        ).fetchall() == [(7, 1, None, None)]

        wrong = connection.execute(
            "SELECT question_id, wrong_count, first_wrong_at, last_user_answer, mastery FROM wrong_book"
        ).fetchall()
        assert wrong == [(7, 3, "2026-01-01 00:00:00", "新答案", "reviewing")]

        schedule = connection.execute(
            "SELECT question_id, stage, next_review_at, review_count, status FROM review_schedule"
        ).fetchall()
        assert schedule == [(7, 1, "2026-01-02 00:00:00", 1, "pending")]

        for table in ("wrong_book", "review_schedule"):
            indexes = connection.execute(f"PRAGMA index_list({table})").fetchall()
            assert any(
                index[2]
                and [column[2] for column in connection.execute(
                    f'PRAGMA index_info("{index[1]}")'
                ).fetchall()] == ["question_id"]
                for index in indexes
            )
    finally:
        connection.close()


def test_mysql_uniqueness_migration_refuses_online_dedupe_and_skips_savepoint(monkeypatch):
    """P1-05: MySQL CREATE INDEX implicitly commits, so duplicate rows must fail before DML."""
    from unittest.mock import MagicMock
    import pytest
    from backend import db

    engine = MagicMock()
    engine.dialect.name = "mysql"
    inspector = MagicMock()
    inspector.get_table_names.return_value = ["wrong_book", "review_schedule"]
    inspector.get_unique_constraints.return_value = []
    inspector.get_indexes.return_value = []

    conn = engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.first.return_value = (1,)

    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "inspect", lambda _e: inspector)

    with pytest.raises(RuntimeError, match="隐式提交事务"):
        db._ensure_question_uniqueness()
    # Must not run destructive dedupe or CREATE INDEX when duplicates exist.
    engine.begin.assert_not_called()

    # Without duplicates, MySQL creates the unique index directly (no begin_nested savepoint)
    # and verifies post-DDL index presence on the active connection.
    created_indexes = {"wrong_book": [], "review_schedule": []}
    inspector.get_indexes.side_effect = lambda table_name: created_indexes[table_name]
    begin_conn = engine.begin.return_value.__enter__.return_value

    def _record_mysql_ddl(stmt, *_args, **_kwargs):
        sql = str(stmt)
        for tbl in created_indexes:
            if f"ON {tbl} (question_id)" in sql and "CREATE UNIQUE INDEX" in sql:
                created_indexes[tbl].append({"unique": True, "column_names": ["question_id"]})

    begin_conn.execute.side_effect = _record_mysql_ddl
    conn.execute.return_value.first.return_value = None
    db._ensure_question_uniqueness()
    begin_conn.begin_nested.assert_not_called()
    assert begin_conn.execute.call_count == 2
    assert len(created_indexes["wrong_book"]) == 1
    assert len(created_indexes["review_schedule"]) == 1
