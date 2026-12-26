"""Synchronization preserves IDs and learning data, with rollback and retry proof."""
import contextlib
import json
import sqlite3
from pathlib import Path

import pytest

from scripts import import_questions_v2 as importer
from scripts import sync_questions_v2 as sync


@pytest.fixture
def corpus_db(tmp_path, monkeypatch):
    path = tmp_path / "library.db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE questions (id INTEGER PRIMARY KEY, platform TEXT, category TEXT, tags TEXT,
                difficulty INTEGER, question_text TEXT, reference_answer TEXT, keywords TEXT,
                created_at TEXT, images TEXT);
            CREATE TABLE question_notes (question_id INTEGER, content TEXT);
            CREATE TABLE submissions (question_id INTEGER, user_answer TEXT);
            CREATE TABLE wrong_book (question_id INTEGER, mastery TEXT);
            CREATE TABLE review_schedule (question_id INTEGER, stage INTEGER);
            INSERT INTO questions VALUES (10,'questions_v2','旧类','原标签',2,'原题','旧答案','旧考点','2020-01-01','保留图片');
            INSERT INTO questions VALUES (20,'questions_v2','旧类','',2,'淘汰题','归档答案','','2020-01-02','');
            INSERT INTO questions VALUES (30,'manual','自定义','',3,'手工题','手工答案','','2020-01-03','');
            INSERT INTO question_notes VALUES (10,'笔记');
            INSERT INTO submissions VALUES (10,'历史回答');
            INSERT INTO wrong_book VALUES (10,'reviewing');
            INSERT INTO review_schedule VALUES (10,3);
        """)
    desired = [{"source_id": "q1", "platform": "questions_v2", "category": "新类", "tags": "新标签",
                "difficulty": 2, "question_text": "原题", "reference_answer": "新答案", "keywords": "新考点"}]
    monkeypatch.setattr(sync, "load_questions", lambda *a, **k: iter(desired))
    monkeypatch.setattr(sync, "historical_titles", lambda _: {})
    return path, desired


def snapshot(path):
    with sqlite3.connect(path) as conn:
        return list(conn.iterdump())


def test_sync_backup_in_place_and_source_id_rename_are_idempotent(corpus_db):
    path, desired = corpus_db
    before = snapshot(path)
    plan = sync.sync_database(path, prune=True)
    assert not plan["written"] and plan["updated"] == 1 and plan["pruned"] == 1
    assert snapshot(path) == before
    assert not (path.parent / "backups").exists()
    desired.append({**desired[0], "source_id": "q2", "question_text": "新增题"})
    report = sync.sync_database(path, write=True, prune=True)
    assert report["written"] and snapshot(Path(report["backup"])) == before
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT reference_answer,images,created_at FROM questions WHERE id=10").fetchone() == ("新答案", "保留图片", "2020-01-01")
        assert conn.execute("SELECT reference_answer FROM questions WHERE id=30").fetchone() == ("手工答案",)
        assert conn.execute("SELECT id FROM questions WHERE question_text='新增题'").fetchone()[0] > 30
        assert conn.execute("SELECT * FROM question_notes").fetchall() == [(10, "笔记")]
        assert conn.execute("SELECT * FROM submissions").fetchall() == [(10, "历史回答")]
        assert conn.execute("SELECT * FROM wrong_book").fetchall() == [(10, "reviewing")]
        assert conn.execute("SELECT * FROM review_schedule").fetchall() == [(10, 3)]
    desired[0]["question_text"] = "新的独立题面"
    assert sync.sync_database(path, write=True, prune=True)["updated"] == 1
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT id FROM questions WHERE question_text='新的独立题面'").fetchone() == (10,)
    unchanged = snapshot(path)
    assert not sync.sync_database(path, write=True, prune=True)["written"]
    assert snapshot(path) == unchanged


def test_sync_refuses_to_delete_referenced_old_question(corpus_db):
    path, _ = corpus_db
    with sqlite3.connect(path) as conn:
        conn.execute("INSERT INTO question_notes VALUES (20, '旧题也有笔记')")
    before = snapshot(path)
    assert sync.sync_database(path, prune=True)["blocked_references"] == {"20": ["question_notes"]}
    with pytest.raises(ValueError, match="关联学习记录"):
        sync.sync_database(path, write=True, prune=True)
    assert snapshot(path) == before
    # Non-destructive updates can still proceed without prune.
    assert sync.sync_database(path, write=True)["written"]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM questions WHERE id=20").fetchone()[0] == 1


def test_historical_title_bootstrap_preserves_question_id(corpus_db, monkeypatch):
    path, desired = corpus_db
    desired[0]["question_text"] = "新题面"
    monkeypatch.setattr(sync, "historical_titles", lambda _: {"q1": {"原题"}})
    report = sync.sync_database(path, write=True)
    assert report["added"] == 0 and report["matched"] == 1
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT question_text FROM questions WHERE id=10").fetchone() == ("新题面",)


def test_unmapped_previous_edition_keeps_learning_records(tmp_path, monkeypatch):
    archive = tmp_path / "review_archive"
    archive.mkdir()
    row = {"item": {"id": "q1", "title": "采集题面"}, "previous_titles": ["旧版题面"]}
    (archive / "originals.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    question = dict(source_id="q1", platform="questions_v2", category="新分类", tags="",
                    difficulty=2, question_text="新版题面", reference_answer="新答案", keywords="")
    monkeypatch.setattr(sync, "load_questions", lambda *a, **k: iter([question]))
    path = tmp_path / "unmapped.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE questions (id INTEGER PRIMARY KEY, platform TEXT, category TEXT, tags TEXT,
                difficulty INTEGER, question_text TEXT, reference_answer TEXT, keywords TEXT, created_at TEXT);
            CREATE TABLE question_notes (question_id INTEGER, content TEXT);
            INSERT INTO questions(id,platform,question_text) VALUES (42,'questions_v2','旧版题面');
            INSERT INTO question_notes VALUES (42,'我的笔记');
        """)
    source = tmp_path / "authored"
    result = sync.sync_database(path, source, write=True)
    assert result["matched"] == 1 and result["added"] == 0 and result["obsolete_ids"] == []
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id,question_text FROM questions").fetchall() == [(42, "新版题面")]
        assert conn.execute("SELECT * FROM question_notes").fetchall() == [(42, "我的笔记")]
        assert conn.execute("SELECT * FROM question_source_map").fetchall() == [("q1", 42)]
    assert not sync.sync_database(path, source, write=True)["written"]


def test_ambiguous_titles_fail_without_writes(corpus_db):
    path, _ = corpus_db
    with sqlite3.connect(path) as conn:
        conn.execute("INSERT INTO questions (id,platform,question_text) VALUES (40,'questions_v2','原题')")
    before = snapshot(path)
    with pytest.raises(ValueError, match="匹配多个数据库题目"):
        sync.sync_database(path, write=True)
    assert snapshot(path) == before


@pytest.mark.parametrize("mode", ["preview", "write", "write_prune"])
def test_cross_round_current_and_historical_title_collision_fails_without_writes(corpus_db, monkeypatch, mode):
    """P1-02: Source A renamed X->Y while new source B reuses title X must be rejected as ambiguous."""
    path, desired = corpus_db
    desired[:] = [
        {**desired[0], "source_id": "A", "question_text": "新标题Y", "reference_answer": "A的新答案"},
        {**desired[0], "source_id": "B", "question_text": "原题", "reference_answer": "B的答案"},
    ]
    monkeypatch.setattr(sync, "historical_titles", lambda _: {"A": {"原题"}})
    before = snapshot(path)

    kwargs = {
        "preview": {"write": False, "prune": False},
        "write": {"write": True, "prune": False},
        "write_prune": {"write": True, "prune": True},
    }[mode]
    with pytest.raises(ValueError, match=r"数据库题目 10 匹配多个源 ID \['A', 'B'\]"):
        sync.sync_database(path, **kwargs)

    assert snapshot(path) == before
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT question_text, reference_answer FROM questions WHERE id=10").fetchone() == ("原题", "旧答案")
        assert conn.execute("SELECT * FROM question_notes").fetchall() == [(10, "笔记")]
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert sync.MAP_TABLE not in tables


def test_partial_failure_rolls_back_all_updates_and_keeps_backup(corpus_db):
    path, desired = corpus_db
    desired.append({**desired[0], "source_id": "q2", "question_text": "explode"})
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TRIGGER fail_new BEFORE INSERT ON questions WHEN NEW.question_text='explode' BEGIN SELECT RAISE(ABORT,'test failure'); END")
    before = snapshot(path)
    with pytest.raises(RuntimeError, match="已回滚"):
        sync.sync_database(path, write=True, prune=True)
    assert snapshot(path) == before
    backups = list((path.parent / "backups").glob("*.db"))
    assert len(backups) == 1 and snapshot(backups[0]) == before


def test_legacy_delete_detaches_mapping_before_sqlite_reuses_id(corpus_db):
    path, desired = corpus_db
    sync.sync_database(path, write=True, prune=True)
    with sqlite3.connect(path) as conn:
        # Simulate the old app/--replace deletion path, which knows no map table.
        conn.execute("DELETE FROM questions WHERE id=10")
        assert conn.execute("SELECT * FROM question_source_map WHERE source_id='q1'").fetchall() == []
        conn.execute("INSERT INTO questions (id,platform,question_text,reference_answer) VALUES (10,'manual','不同的手工题','不应被同步覆盖')")
    report = sync.sync_database(path, write=True)
    assert report["added"] == 1
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT reference_answer FROM questions WHERE id=10").fetchone() == ("不应被同步覆盖",)
        assert conn.execute("SELECT question_id FROM question_source_map WHERE source_id='q1'").fetchone()[0] != 10


def test_backup_uses_delete_journal_mode_and_passes_integrity_check_from_wal(corpus_db):
    path, _ = corpus_db
    with contextlib.closing(sqlite3.connect(path)) as wal_conn:
        assert wal_conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
        wal_conn.execute("PRAGMA wal_autocheckpoint=0")
        wal_conn.execute("INSERT INTO question_notes VALUES (10, '未检查点的WAL笔记')")
        wal_conn.commit()
        wal_file = Path(f"{path}-wal")
        assert wal_file.exists() and wal_file.stat().st_size > 0

        report = sync.sync_database(path, write=True)

    backup_path = Path(report["backup"])
    assert report["written"]
    assert backup_path.parent == path.parent / "backups"
    assert backup_path.name.startswith("before-corpus-sync-") and backup_path.suffix == ".db"
    assert not Path(f"{backup_path}-wal").exists()
    assert not Path(f"{backup_path}-shm").exists()

    with contextlib.closing(sqlite3.connect(backup_path)) as backup_conn:
        assert backup_conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert backup_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        notes = backup_conn.execute("SELECT question_id, content FROM question_notes ORDER BY content").fetchall()
        assert (10, "未检查点的WAL笔记") in notes
        assert backup_conn.execute("SELECT reference_answer FROM questions WHERE id=10").fetchone() == ("旧答案",)


def test_backup_failure_cleans_up_partial_file_and_leaves_db_untouched(corpus_db, monkeypatch):
    path, _ = corpus_db
    before = snapshot(path)
    real_connect = sqlite3.connect

    class FailingBackupConnection(sqlite3.Connection):
        def backup(self, target, *args, **kwargs):
            raise sqlite3.OperationalError("simulated backup failure")

    def fake_connect(database, *args, **kwargs):
        if isinstance(database, str) and database.endswith("?mode=ro"):
            kwargs["factory"] = FailingBackupConnection
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sync.sqlite3, "connect", fake_connect)
    with pytest.raises(sqlite3.OperationalError, match="simulated backup failure"):
        sync.sync_database(path, write=True)

    assert snapshot(path) == before
    assert list((path.parent / "backups").glob("*")) == []


def test_backup_integrity_check_failure_cleans_up_file_and_leaves_db_untouched(corpus_db, monkeypatch):
    path, _ = corpus_db
    before = snapshot(path)
    real_connect = sqlite3.connect

    class BadIntegrityCursor:
        def fetchone(self):
            return ("corrupt page 1",)

    class BadIntegrityConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.strip().upper() == "PRAGMA INTEGRITY_CHECK":
                return BadIntegrityCursor()
            return super().execute(sql, *args, **kwargs)

    def fake_connect(database, *args, **kwargs):
        if isinstance(database, Path) and database.parent == path.parent / "backups":
            kwargs["factory"] = BadIntegrityConnection
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sync.sqlite3, "connect", fake_connect)
    with pytest.raises(RuntimeError, match="备份完整性检查失败"):
        sync.sync_database(path, write=True)

    assert snapshot(path) == before
    assert list((path.parent / "backups").glob("*")) == []


def test_backup_keyboard_interrupt_cleans_up_partial_and_sidecars_and_leaves_db_untouched(corpus_db, monkeypatch):
    path, _ = corpus_db
    before = snapshot(path)
    real_connect = sqlite3.connect
    partial_paths = []

    class InterruptingBackupConnection(sqlite3.Connection):
        def backup(self, target, *args, **kwargs):
            # 模拟备份写到一半且生成了 sidecar 文件时收到 Ctrl-C。
            target.execute("CREATE TABLE partial_data (x INTEGER)")
            target.commit()
            assert partial_paths
            for suffix in ("-wal", "-shm", "-journal"):
                Path(f"{partial_paths[-1]}{suffix}").write_bytes(b"sidecar")
            raise KeyboardInterrupt("simulated interrupt during backup")

    def fake_connect(database, *args, **kwargs):
        if isinstance(database, Path) and database.parent == path.parent / "backups":
            assert database.name.endswith(".db.partial")
            partial_paths.append(database)
        if isinstance(database, str) and database.endswith("?mode=ro"):
            kwargs["factory"] = InterruptingBackupConnection
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sync.sqlite3, "connect", fake_connect)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt during backup"):
        sync.sync_database(path, write=True)

    assert len(partial_paths) == 1
    assert snapshot(path) == before
    assert list((path.parent / "backups").glob("*")) == []


def test_backup_cleanup_permission_error_preserves_original_error_and_cleans_remaining_sidecars(corpus_db, monkeypatch):
    path, _ = corpus_db
    before = snapshot(path)
    real_connect = sqlite3.connect
    real_unlink = Path.unlink
    partial_paths = []

    class FailingBackupConnection(sqlite3.Connection):
        def backup(self, target, *args, **kwargs):
            target.execute("CREATE TABLE partial_data (x INTEGER)")
            target.commit()
            assert partial_paths
            for suffix in ("-wal", "-shm", "-journal"):
                Path(f"{partial_paths[-1]}{suffix}").write_bytes(b"sidecar")
            raise sqlite3.OperationalError("simulated backup failure")

    def fake_connect(database, *args, **kwargs):
        if isinstance(database, Path) and database.parent == path.parent / "backups":
            assert database.name.endswith(".db.partial")
            partial_paths.append(database)
        if isinstance(database, str) and database.endswith("?mode=ro"):
            kwargs["factory"] = FailingBackupConnection
        return real_connect(database, *args, **kwargs)

    def fake_unlink(self, *args, **kwargs):
        if partial_paths and self == partial_paths[-1]:
            raise PermissionError("locked by antivirus")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(sync.sqlite3, "connect", fake_connect)
    monkeypatch.setattr(Path, "unlink", fake_unlink)

    with pytest.warns(RuntimeWarning, match="无法清理同步临时备份文件") as recorded_warnings:
        with pytest.raises(sqlite3.OperationalError, match="simulated backup failure"):
            sync.sync_database(path, write=True)

    assert len(partial_paths) == 1
    partial_path = partial_paths[0]
    assert len(recorded_warnings) == 1
    warning_text = str(recorded_warnings[0].message)
    assert str(partial_path) in warning_text
    assert "locked by antivirus" in warning_text
    assert partial_path.exists()
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(f"{partial_path}{suffix}").exists()
    assert list((path.parent / "backups").glob("*")) == [partial_path]
    assert snapshot(path) == before


def test_backup_journal_mode_failure_cleans_up_partial_and_leaves_db_untouched(corpus_db, monkeypatch):
    path, _ = corpus_db
    before = snapshot(path)
    real_connect = sqlite3.connect
    partial_paths = []

    class BadJournalModeCursor:
        def fetchone(self):
            return ("wal",)

    class BadJournalModeConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.strip().upper() == "PRAGMA JOURNAL_MODE=DELETE":
                return BadJournalModeCursor()
            return super().execute(sql, *args, **kwargs)

    def fake_connect(database, *args, **kwargs):
        if isinstance(database, Path) and database.parent == path.parent / "backups":
            assert database.name.endswith(".db.partial")
            partial_paths.append(database)
            kwargs["factory"] = BadJournalModeConnection
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sync.sqlite3, "connect", fake_connect)
    with pytest.raises(RuntimeError, match="备份日志模式切换失败"):
        sync.sync_database(path, write=True)

    assert len(partial_paths) == 1
    assert snapshot(path) == before
    assert list((path.parent / "backups").glob("*")) == []


def test_sync_rejects_directory_path_with_file_not_found(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "load_questions", lambda *a, **k: iter([]))
    monkeypatch.setattr(sync, "historical_titles", lambda _: {})
    with pytest.raises(FileNotFoundError, match="数据库文件不存在"):
        sync.sync_database(tmp_path)


@pytest.mark.parametrize("write", [False, True])
def test_sync_rejects_missing_file_path_with_file_not_found(tmp_path, monkeypatch, write):
    monkeypatch.setattr(sync, "load_questions", lambda *a, **k: iter([]))
    monkeypatch.setattr(sync, "historical_titles", lambda _: {})
    missing_path = tmp_path / "does_not_exist.db"
    with pytest.raises(FileNotFoundError, match="数据库文件不存在"):
        sync.sync_database(missing_path, write=write)


def test_backup_readonly_connection_passes_timeout_30(corpus_db, monkeypatch):
    path, _ = corpus_db
    real_connect = sqlite3.connect
    ro_calls = []

    def spy_connect(database, *args, **kwargs):
        if isinstance(database, str) and database.endswith("?mode=ro"):
            ro_calls.append((database, args, dict(kwargs)))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sync.sqlite3, "connect", spy_connect)
    report = sync.sync_database(path, write=True)

    assert report["written"]
    assert len(ro_calls) == 1
    _database, _args, kwargs = ro_calls[0]
    assert kwargs.get("uri") is True
    assert kwargs.get("timeout") == 30


@pytest.mark.parametrize("dependent_kind", ["submissions", "wrong_book", "review_schedule", "question_notes"])
def test_import_replace_refuses_dependents_via_subquery(tmp_path, monkeypatch, dependent_kind):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from backend import db as database
    from backend.models import Question, QuestionNote, ReviewSchedule, Submission, WrongBook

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

    engine = create_engine("sqlite://")
    database.Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "SessionLocal", session_factory)
    monkeypatch.setattr(database, "init_db", lambda: None)
    try:
        with session_factory() as session:
            q1 = Question(platform="questions_v2", question_text="旧题一", reference_answer="旧答案一")
            q2 = Question(platform="questions_v2", question_text="旧题二", reference_answer="旧答案二")
            session.add_all([q1, q2])
            session.flush()
            # Attach dependent record to the second question to verify the subquery covers all v2 IDs.
            if dependent_kind == "submissions":
                session.add(Submission(question_id=q2.id, user_answer="我的回答"))
            elif dependent_kind == "wrong_book":
                session.add(WrongBook(question_id=q2.id, mastery="reviewing"))
            elif dependent_kind == "review_schedule":
                session.add(ReviewSchedule(question_id=q2.id, stage=1))
            elif dependent_kind == "question_notes":
                session.add(QuestionNote(question_id=q2.id, content="重点记忆"))
            session.commit()

        with pytest.raises(ValueError, match="已有学习记录关联这些题目"):
            importer.import_questions(tmp_path, replace=True)

        with session_factory() as session:
            titles = {row.question_text for row in session.query(Question).all()}
            assert titles == {"旧题一", "旧题二"}
    finally:
        engine.dispose()
