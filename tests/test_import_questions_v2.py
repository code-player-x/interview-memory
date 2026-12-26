"""questions_v2 到应用数据模型的导入前校验。"""
import os
import shutil
import sys
import json

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import import_questions_v2 as importer  # noqa: E402


def test_curated_questions_v2_is_complete_and_answered():
    questions = list(importer.load_questions(importer.DEFAULT_SOURCE))
    assert len(questions) == importer.CURATED_QUESTION_COUNT
    assert len({item["question_text"] for item in questions}) == len(questions)
    assert all(item["reference_answer"] for item in questions)
    assert {item["category"] for item in questions} == set(importer.DOMAIN_LABELS.values())


def test_import_deduplicates_same_batch_and_preserves_first_answer(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from backend import db as database
    from backend.models import Question

    source = tmp_path / "source"
    source.mkdir()
    (source / "agent.jsonl").write_text("\n".join(json.dumps(item) for item in [
        {"title": "重复题", "answer": "第一份答案"},
        {"title": "重复题", "answer": "第二份答案"},
        {"title": "已有题", "answer": "更新答案"},
    ]), encoding="utf-8")
    (source / "go.jsonl").write_text(json.dumps({
        "title": "重复题", "answer": "另一分类答案",
    }), encoding="utf-8")

    # 独立内存库，不依赖全局 API 测试库或用户配置。
    engine = create_engine("sqlite://")
    database.Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "SessionLocal", session_factory)
    monkeypatch.setattr(database, "init_db", lambda: None)
    try:
        with session_factory() as session:
            session.add(Question(platform="questions_v2", question_text="已有题", reference_answer="原答案"))
            session.commit()

        with pytest.raises(ValueError, match="分类文件不完整"):
            importer.import_questions(source, replace=True)
        assert importer.import_questions(source) == (4, 1, 3)
        with session_factory() as session:
            rows = {row.question_text: row for row in session.query(Question).all()}
            assert session.query(Question).count() == 2
            assert rows["重复题"].reference_answer == "第一份答案"
            assert rows["重复题"].category == importer.DOMAIN_LABELS["agent"]
            assert rows["已有题"].reference_answer == "原答案"
        assert importer.import_questions(source) == (4, 0, 4)
    finally:
        engine.dispose()


def test_missing_domain_is_rejected_before_import(tmp_path):
    (tmp_path / "redis.jsonl").write_text('{"id":"q1","title":"题目","answer":"答案"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="分类文件不完整"):
        list(importer.load_questions(tmp_path))


def test_truncated_corpus_is_rejected_before_import(tmp_path):
    for domain in importer.DOMAIN_LABELS:
        source = importer.DEFAULT_SOURCE / f"{domain}.jsonl"
        shutil.copyfile(source, tmp_path / source.name)
    redis = tmp_path / "redis.jsonl"
    redis.write_text("\n".join(redis.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="题库数量不符"):
        list(importer.load_questions(tmp_path))


def _make_wal_sqlite_engine(db_path):
    from sqlalchemy import create_engine, event

    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()

    return engine


@pytest.mark.parametrize("record", ["note", "mastery"])
def test_import_replace_blocks_concurrent_write_without_orphans(tmp_path, monkeypatch, record):
    """替换先取得写锁时，并发写笔记或斩题必须在旧题删除后返回 404。"""
    import threading
    import time
    from fastapi import HTTPException
    from sqlalchemy import event
    from sqlalchemy.orm import sessionmaker
    from backend import db as database
    from backend.mastery_routes import mark_mastered
    from backend.models import Question, QuestionMastery, QuestionNote
    from backend.notes_routes import NoteIn, create_note

    def write_progress(db):
        if record == "mastery":
            mark_mastered(10, db=db)
        else:
            create_note(10, NoteIn(content="并发笔记"), db=db)

    incoming = [{
        "platform": "questions_v2",
        "category": "Redis",
        "tags": "Redis",
        "difficulty": 2,
        "question_text": "替换后的新题",
        "reference_answer": "新答案",
        "keywords": "考点",
    }]
    monkeypatch.setattr(importer, "load_questions", lambda *a, **k: iter(incoming))

    engine = _make_wal_sqlite_engine(tmp_path / "concurrent_replace.db")
    database.Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(database, "SessionLocal", session_factory)
    monkeypatch.setattr(database, "init_db", lambda: None)

    try:
        with session_factory() as session:
            # 故意不添加任何更高主键的保护行，直接验证 SQLite 不会复用被删除的最大题号 id=10。
            session.add(
                Question(id=10, platform="questions_v2", question_text="旧题", reference_answer="旧答案")
            )
            session.commit()

        before_delete_barrier = threading.Barrier(2, timeout=5)
        writer_finished = threading.Event()
        writer_outcome = {}

        def _concurrent_writer():
            with session_factory() as writer_db:
                try:
                    before_delete_barrier.wait()
                    write_progress(writer_db)
                    writer_outcome["status"] = "created"
                except HTTPException as exc:
                    writer_db.rollback()
                    writer_outcome["status"] = exc.status_code
                except BaseException as exc:  # pragma: no cover - diagnostic fallback
                    writer_db.rollback()
                    writer_outcome["error"] = exc
                finally:
                    writer_finished.set()

        @event.listens_for(engine, "before_cursor_execute")
        def _pause_before_delete(_conn, _cursor, statement, _params, _ctx, _executemany):
            if statement.lstrip().upper().startswith("DELETE FROM QUESTIONS"):
                # 与并发写入线程在“依赖检查完成、尚未执行 DELETE”的窗口期会合。
                before_delete_barrier.wait()
                # 给并发线程足够时间尝试抢写；若未提前持有写锁，它会在此期间提交并制造孤立记录。
                time.sleep(0.2)
                writer_outcome["blocked_before_delete"] = not writer_finished.is_set()

        writer_thread = threading.Thread(target=_concurrent_writer)
        writer_thread.start()
        try:
            result = importer.import_questions(tmp_path, replace=True)
        finally:
            writer_thread.join(timeout=10)

        assert not writer_thread.is_alive()
        assert "error" not in writer_outcome, writer_outcome.get("error")
        assert writer_outcome.get("blocked_before_delete") is True
        assert writer_outcome.get("status") == 404
        assert result == (1, 1, 0)

        with session_factory() as session:
            questions = session.query(Question).order_by(Question.id).all()
            existing_ids = {q.id for q in questions}
            assert 10 not in existing_ids
            assert all(q.id > 10 for q in questions)
            assert {q.question_text for q in questions} == {"替换后的新题"}
            assert session.query(QuestionNote).count() == 0
            assert session.query(QuestionMastery).count() == 0

            # 过期页面再次提交旧题的学习记录也必须返回 404。
            with pytest.raises(HTTPException) as exc_info:
                write_progress(session)
            assert exc_info.value.status_code == 404
            assert session.query(QuestionNote).count() == 0
            assert session.query(QuestionMastery).count() == 0
    finally:
        engine.dispose()


@pytest.mark.parametrize("record", ["note", "mastery"])
def test_import_replace_waits_for_active_writer_then_refuses(tmp_path, monkeypatch, record):
    """笔记或斩题先取得写锁时，替换必须等到记录提交并拒绝删除原题。"""
    import threading
    import time
    from sqlalchemy.orm import sessionmaker
    from backend import db as database
    from backend.models import Question, QuestionMastery, QuestionNote

    incoming = [{
        "platform": "questions_v2",
        "category": "Redis",
        "tags": "Redis",
        "difficulty": 2,
        "question_text": "替换后的新题",
        "reference_answer": "新答案",
        "keywords": "考点",
    }]
    monkeypatch.setattr(importer, "load_questions", lambda *a, **k: iter(incoming))

    engine = _make_wal_sqlite_engine(tmp_path / "writer_first.db")
    database.Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(database, "SessionLocal", session_factory)
    monkeypatch.setattr(database, "init_db", lambda: None)

    try:
        with session_factory() as session:
            session.add(Question(id=10, platform="questions_v2", question_text="旧题", reference_answer="旧答案"))
            session.commit()

        writer_locked = threading.Event()
        writer_error = {}

        def _hold_lock_and_commit_progress():
            with session_factory() as writer_db:
                try:
                    updated = (
                        writer_db.query(Question)
                        .filter_by(id=10)
                        .update({"id": Question.id}, synchronize_session=False)
                    )
                    assert updated == 1
                    if record == "mastery":
                        writer_db.add(QuestionMastery(question_id=10))
                    else:
                        writer_db.add(QuestionNote(question_id=10, content="先到笔记"))
                    writer_db.flush()
                    writer_locked.set()
                    time.sleep(0.2)
                    writer_db.commit()
                except BaseException as exc:  # pragma: no cover - diagnostic fallback
                    writer_db.rollback()
                    writer_error["error"] = exc
                    writer_locked.set()

        writer_thread = threading.Thread(target=_hold_lock_and_commit_progress)
        writer_thread.start()
        try:
            assert writer_locked.wait(timeout=5)
            with pytest.raises(ValueError, match="已有学习记录关联这些题目"):
                importer.import_questions(tmp_path, replace=True)
        finally:
            writer_thread.join(timeout=10)

        assert not writer_thread.is_alive()
        assert "error" not in writer_error
        with session_factory() as session:
            assert session.query(Question).filter_by(id=10).count() == 1
            model = QuestionMastery if record == "mastery" else QuestionNote
            assert session.query(model).filter_by(question_id=10).count() == 1
    finally:
        engine.dispose()


def test_replace_existing_v2_non_sqlite_branch_deletes_only_locked_rows():
    """验证非 SQLite 分支（PG/MySQL）的分批删除与依赖拒绝逻辑。"""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from backend import db as database
    from backend.models import Question, QuestionNote, ReviewSchedule, Submission, WrongBook

    engine = create_engine("sqlite://")
    database.Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    try:
        with session_factory() as session:
            session.add_all([
                Question(platform="questions_v2", question_text=f"旧题-{i}", reference_answer="答案")
                for i in range(505)
            ])
            session.add(Question(platform="manual", question_text="手工题", reference_answer="手工答案"))
            session.commit()

            importer._replace_existing_v2(
                session,
                Question=Question,
                Submission=Submission,
                WrongBook=WrongBook,
                ReviewSchedule=ReviewSchedule,
                QuestionNote=QuestionNote,
                dialect_name="postgresql",
            )
            session.commit()

            remaining = session.query(Question).all()
            assert len(remaining) == 1
            assert remaining[0].platform == "manual"
    finally:
        engine.dispose()


def test_import_replace_on_empty_sqlite_table_serializes_concurrent_imports(tmp_path, monkeypatch):
    """P2-02: 空库并发导入/替换时互斥锁阻止双份重复入库。"""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from sqlalchemy.orm import sessionmaker
    from backend import db as database
    from backend.models import Question

    incoming = [
        {
            "platform": "questions_v2",
            "category": "Redis",
            "tags": "Redis",
            "difficulty": 2,
            "question_text": f"空库并发题-{i}",
            "reference_answer": "标准答案",
            "keywords": "考点",
        }
        for i in range(5)
    ]
    monkeypatch.setattr(importer, "load_questions", lambda *a, **k: iter(incoming))

    engine = _make_wal_sqlite_engine(tmp_path / "empty_concurrent.db")
    database.Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(database, "SessionLocal", session_factory)
    monkeypatch.setattr(database, "init_db", lambda: None)
    try:
        barrier = threading.Barrier(2, timeout=5)

        def _worker():
            barrier.wait()
            return importer.import_questions(tmp_path, replace=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_worker)
            f2 = pool.submit(_worker)
            assert f1.result(timeout=15) == (5, 5, 0)
            assert f2.result(timeout=15) == (5, 5, 0)

        with session_factory() as session:
            rows = session.query(Question).order_by(Question.id).all()
            assert len(rows) == 5
            assert len({r.question_text for r in rows}) == 5
    finally:
        engine.dispose()


def test_acquire_v2_import_lock_emits_dialect_specific_locks():
    """P2-02: 验证 PostgreSQL 咨询锁与 MySQL 命名锁的方言分支。"""
    from unittest.mock import MagicMock
    from backend.models import Question

    pg_db = MagicMock()
    release_pg = importer._acquire_v2_import_lock(pg_db, Question=Question, dialect_name="postgresql")
    assert release_pg is None
    sql_arg, params_arg = pg_db.execute.call_args.args
    assert "pg_advisory_xact_lock" in str(sql_arg)
    assert params_arg == {"key": importer.PG_IMPORT_V2_LOCK_KEY}

    mysql_db = MagicMock()
    mysql_db.execute.return_value.scalar.return_value = 1
    release_mysql = importer._acquire_v2_import_lock(mysql_db, Question=Question, dialect_name="mysql")
    assert callable(release_mysql)
    assert "GET_LOCK" in str(mysql_db.execute.call_args.args[0])
    release_mysql()
    assert "RELEASE_LOCK" in str(mysql_db.execute.call_args.args[0])


def test_import_replace_blocks_concurrent_submission_and_preserves_question_identity(tmp_path, monkeypatch):
    """P1-01: Concurrent submission between dependency check and DELETE cannot create orphan or cross-question records."""
    import threading
    import time
    from fastapi import HTTPException
    from sqlalchemy import event
    from sqlalchemy.orm import sessionmaker
    import backend.app as appmod
    from backend import db as database
    from backend.models import Question, Submission, WrongBook

    incoming = [{
        "platform": "questions_v2",
        "category": "Redis",
        "tags": "Redis",
        "difficulty": 2,
        "question_text": "替换后的新题",
        "reference_answer": "新答案",
        "keywords": "考点",
    }]
    monkeypatch.setattr(importer, "load_questions", lambda *a, **k: iter(incoming))

    engine = _make_wal_sqlite_engine(tmp_path / "concurrent_submit_replace.db")
    database.Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(database, "SessionLocal", session_factory)
    monkeypatch.setattr(database, "init_db", lambda: None)

    try:
        with session_factory() as session:
            session.add(
                Question(id=10, platform="questions_v2", question_text="旧题", reference_answer="旧答案")
            )
            session.commit()

        before_delete_barrier = threading.Barrier(2, timeout=5)
        writer_finished = threading.Event()
        writer_outcome = {}

        def _concurrent_submission_writer():
            with session_factory() as sub_db:
                try:
                    q_snapshot = sub_db.get(Question, 10)
                    assert q_snapshot is not None
                    sub_db.rollback()
                    before_delete_barrier.wait()
                    appmod._persist_answer_result(
                        sub_db, q_snapshot, "并发作答", False, "错解", "概念混淆", "agent",
                    )
                    sub_db.commit()
                    writer_outcome["status"] = "created"
                except HTTPException as exc:
                    sub_db.rollback()
                    writer_outcome["status"] = exc.status_code
                except BaseException as exc:  # pragma: no cover - diagnostic fallback
                    sub_db.rollback()
                    writer_outcome["error"] = exc
                finally:
                    writer_finished.set()

        @event.listens_for(engine, "before_cursor_execute")
        def _pause_before_delete(_conn, _cursor, statement, _params, _ctx, _executemany):
            if statement.lstrip().upper().startswith("DELETE FROM QUESTIONS"):
                before_delete_barrier.wait()
                time.sleep(0.2)
                writer_outcome["blocked_before_delete"] = not writer_finished.is_set()

        writer_thread = threading.Thread(target=_concurrent_submission_writer)
        writer_thread.start()
        try:
            result = importer.import_questions(tmp_path, replace=True)
        finally:
            writer_thread.join(timeout=10)

        assert not writer_thread.is_alive()
        assert "error" not in writer_outcome, writer_outcome.get("error")
        assert writer_outcome.get("blocked_before_delete") is True
        assert writer_outcome.get("status") == 404
        assert result == (1, 1, 0)

        with session_factory() as session:
            questions = session.query(Question).order_by(Question.id).all()
            assert len(questions) == 1
            assert questions[0].id > 10
            assert questions[0].question_text == "替换后的新题"
            assert session.query(Submission).count() == 0
            assert session.query(WrongBook).count() == 0
    finally:
        engine.dispose()
