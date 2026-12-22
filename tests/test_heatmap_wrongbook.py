"""Regression tests for heatmap activity aggregation, wrong-book clustering, and PDF export/backup boundary."""
import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.app as appmod
import backend.timeutil as timeutil
from backend import models, retry
from backend.db import Base, get_db
from backend.retry_models import JudgmentRetry
from backend.timeutil import utcnow_naive
from scripts.backup_data import create_snapshot, restore_snapshot, verify_snapshot


@pytest.fixture
def hw_api(cross_backend_db, monkeypatch):
    _engine, sessions = cross_backend_db

    def dependency():
        with sessions() as db:
            yield db

    monkeypatch.setattr(appmod, "init_db", lambda: None)
    appmod.app.dependency_overrides[get_db] = dependency
    try:
        with TestClient(appmod.app) as client:
            yield client, sessions
    finally:
        appmod.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def sqlite_hw_api(tmp_path, monkeypatch):
    db_path = tmp_path / "hw_sqlite.db"
    engine = create_engine(
        "sqlite:///" + db_path.as_posix(),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autoflush=False)

    def dependency():
        with sessions() as db:
            yield db

    monkeypatch.setattr(appmod, "init_db", lambda: None)
    appmod.app.dependency_overrides[get_db] = dependency
    try:
        with TestClient(appmod.app) as client:
            yield client, sessions, db_path
    finally:
        appmod.app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def test_activity_daily_aggregation_matches_submissions_across_normal_and_recovered_pending(hw_api, monkeypatch):
    client, sessions = hw_api
    # Pin UTC clock deterministically to avoid ever crossing local midnight during test execution.
    fixed_now = datetime(2026, 5, 10, 12, 0, 0)
    clock = [fixed_now - timedelta(minutes=10)]
    monkeypatch.setattr(timeutil, "utcnow_naive", lambda: clock[0])
    monkeypatch.setattr(appmod, "utcnow_naive", lambda: clock[0])
    monkeypatch.setattr(retry, "utcnow_naive", lambda: clock[0])

    q1 = client.post("/api/questions/import", json={
        "category": "Java", "question_text": "HashMap 扩容机制？",
        "reference_answer": "HashMap 负载因子 0.75，扩容为原容量两倍。",
    }).json()["id"]
    q2 = client.post("/api/questions/import", json={
        "category": "并发", "question_text": "volatile 原理？",
        "reference_answer": "内存屏障保证可见性与有序性，不保证原子性。",
    }).json()["id"]

    clock[0] = fixed_now
    # 1) Correct answer (heuristic)
    assert client.post("/api/answer", json={
        "question_id": q1, "user_answer": "HashMap 负载因子 0.75，扩容为原容量两倍。",
    }).json()["is_correct"] is True
    # 2) Wrong answer (heuristic)
    assert client.post("/api/answer", json={
        "question_id": q2, "user_answer": "完全无关的错误回答",
    }).json()["is_correct"] is False
    # 3) Pending answer that later recovers as wrong via retry queue
    async def offline(*_args):
        return None, "offline", "judge_error", "pending"

    async def recovered(*_args):
        return False, "遗漏要点", "概念混淆", "agent"

    monkeypatch.setattr(appmod, "judge", offline)
    pending_resp = client.post("/api/answer", json={
        "question_id": q1, "user_answer": "待判作答",
    }).json()
    assert pending_resp["source"] == "pending"

    with sessions() as db:
        queued = db.get(JudgmentRetry, pending_resp["submission_id"])
        queued.next_attempt_at = fixed_now - timedelta(minutes=1)
        db.commit()

    monkeypatch.setattr(retry, "SessionLocal", sessions)
    monkeypatch.setattr(retry, "has_remote_judge", lambda: True)
    monkeypatch.setattr(retry, "judge", recovered)
    assert retry.run_pending_retries() == 1

    activity = client.get("/api/activity").json()
    with sessions() as db:
        subs = db.query(models.Submission).all()
    by_day = {}
    for s in subs:
        day = s.submitted_at.replace(tzinfo=timezone.utc).astimezone().date().isoformat()
        bucket = by_day.setdefault(day, {"answered": 0, "correct": 0, "wrong": 0})
        bucket["answered"] += 1
        if s.is_correct is True:
            bucket["correct"] += 1
        elif s.is_correct is False:
            bucket["wrong"] += 1

    assert len(activity) == len(by_day) == 1
    row = activity[0]
    expected = by_day[row["day"]]
    assert (row["answered"], row["correct"], row["wrong"]) == (
        expected["answered"], expected["correct"], expected["wrong"]
    ) == (3, 1, 2)


def test_activity_daily_aggregation_across_local_midnight(hw_api, monkeypatch):
    client, sessions = hw_api
    local_tz = datetime.now().astimezone().tzinfo
    day1_utc = datetime(2026, 5, 10, 23, 55, 0, tzinfo=local_tz).astimezone(timezone.utc).replace(tzinfo=None)
    day2_utc = datetime(2026, 5, 11, 0, 5, 0, tzinfo=local_tz).astimezone(timezone.utc).replace(tzinfo=None)
    clock = [day1_utc - timedelta(hours=1)]
    monkeypatch.setattr(timeutil, "utcnow_naive", lambda: clock[0])
    monkeypatch.setattr(appmod, "utcnow_naive", lambda: clock[0])
    monkeypatch.setattr(retry, "utcnow_naive", lambda: clock[0])

    q1 = client.post("/api/questions/import", json={
        "category": "Java", "question_text": "HashMap 扩容机制？",
        "reference_answer": "HashMap 负载因子 0.75，扩容为原容量两倍。",
    }).json()["id"]
    q2 = client.post("/api/questions/import", json={
        "category": "并发", "question_text": "volatile 原理？",
        "reference_answer": "内存屏障保证可见性与有序性，不保证原子性。",
    }).json()["id"]

    # Day 1 (23:55 local): 1 correct + 1 pending
    clock[0] = day1_utc
    assert client.post("/api/answer", json={
        "question_id": q1, "user_answer": "HashMap 负载因子 0.75，扩容为原容量两倍。",
    }).json()["is_correct"] is True

    async def offline(*_args):
        return None, "offline", "judge_error", "pending"

    async def recovered(*_args):
        return False, "遗漏要点", "概念混淆", "agent"

    orig_judge = appmod.judge
    monkeypatch.setattr(appmod, "judge", offline)
    pending_resp = client.post("/api/answer", json={
        "question_id": q1, "user_answer": "跨午夜待判作答",
    }).json()
    assert pending_resp["source"] == "pending"

    # Day 2 (00:05 local): 1 wrong + recover Day 1 pending (must still credit Day 1)
    monkeypatch.setattr(appmod, "judge", orig_judge)
    clock[0] = day2_utc
    assert client.post("/api/answer", json={
        "question_id": q2, "user_answer": "完全无关的错误回答",
    }).json()["is_correct"] is False

    monkeypatch.setattr(retry, "SessionLocal", sessions)
    monkeypatch.setattr(retry, "has_remote_judge", lambda: True)
    monkeypatch.setattr(retry, "judge", recovered)
    assert retry.run_pending_retries() == 1

    activity = client.get("/api/activity").json()
    with sessions() as db:
        subs = db.query(models.Submission).all()
    by_day = {}
    for s in subs:
        day = s.submitted_at.replace(tzinfo=timezone.utc).astimezone().date().isoformat()
        bucket = by_day.setdefault(day, {"answered": 0, "correct": 0, "wrong": 0})
        bucket["answered"] += 1
        if s.is_correct is True:
            bucket["correct"] += 1
        elif s.is_correct is False:
            bucket["wrong"] += 1

    assert [row["day"] for row in activity] == ["2026-05-10", "2026-05-11"]
    assert set(by_day) == {"2026-05-10", "2026-05-11"}
    actual = {row["day"]: (row["answered"], row["correct"], row["wrong"]) for row in activity}
    expected_from_subs = {
        day: (b["answered"], b["correct"], b["wrong"]) for day, b in by_day.items()
    }
    assert actual == expected_from_subs == {
        "2026-05-10": (2, 1, 1),
        "2026-05-11": (1, 0, 1),
    }


def test_wrong_book_filters_and_reason_clustering(hw_api):
    client, sessions = hw_api
    q1 = client.post("/api/questions/import", json={
        "category": "Redis", "question_text": "缓存穿透？", "reference_answer": "布隆过滤器",
    }).json()["id"]
    q2 = client.post("/api/questions/import", json={
        "category": "Redis", "question_text": "缓存雪崩？", "reference_answer": "随机过期时间",
    }).json()["id"]
    q3 = client.post("/api/questions/import", json={
        "category": "MySQL", "question_text": "MVCC？", "reference_answer": "ReadView + Undo Log",
    }).json()["id"]
    with sessions() as db:
        now = utcnow_naive()
        db.add_all([
            models.WrongBook(question_id=q1, wrong_count=3, error_reason="概念混淆", mastery="reviewing", first_wrong_at=now, updated_at=now),
            models.WrongBook(question_id=q2, wrong_count=2, error_reason="概念混淆", mastery="mastered", first_wrong_at=now, updated_at=now),
            models.WrongBook(question_id=q3, wrong_count=1, error_reason="", mastery="learning", first_wrong_at=now, updated_at=now),
        ])
        db.commit()

    redis_only = client.get("/api/wrong-book", params={"category": "Redis", "only_reviewing": "true"}).json()
    assert [r["question_id"] for r in redis_only] == [q1]

    grouped = client.get("/api/wrong-book", params={"group_by_reason": "true"}).json()
    reasons = {g["reason"]: [i["question_id"] for i in g["items"]] for g in grouped["groups"]}
    assert set(reasons["概念混淆"]) == {q1, q2}
    assert reasons["未归类"] == [q3]


def test_pdf_export_excluded_from_backup_snapshot_and_regeneratable(sqlite_hw_api, tmp_path, monkeypatch):
    client, sessions, db_path = sqlite_hw_api
    base_dir = tmp_path / "app_root"
    images_dir = base_dir / "data" / "images"
    images_dir.mkdir(parents=True)
    monkeypatch.setattr(appmod, "BASE_DIR", str(base_dir))

    qid = client.post("/api/questions/import", json={
        "category": "", "question_text": "无分类错题 PDF 测试", "reference_answer": "参考答案内容",
    }).json()["id"]
    with sessions() as db:
        db.add(models.WrongBook(
            question_id=qid, wrong_count=None, last_user_answer="错答",
            error_reason="遗漏要点", mastery="learning",
        ))
        db.commit()

    export = client.get("/api/wrong-book/export-pdf")
    assert export.status_code == 200
    pdf_file = base_dir / "data" / "wrong_book_export.pdf"
    assert pdf_file.is_file()

    download = client.get("/data/wrong_book_export.pdf")
    assert download.status_code == 200
    assert "no-store" in download.headers.get("cache-control", "")
    assert download.content.startswith(b"%PDF")

    # Backup snapshot covers SQLite + images only; exported PDF is excluded.
    snapshot_dir = tmp_path / "snapshot"
    create_snapshot(db_path, images_dir, snapshot_dir)
    verify_snapshot(snapshot_dir)
    assert not (snapshot_dir / "wrong_book_export.pdf").exists()
    assert not list(snapshot_dir.rglob("*.pdf"))

    # Add a post-snapshot wrong-book entry to the original DB to prove restoration truly reads
    # the restored snapshot (count == 1) rather than accidentally hitting the original DB (count == 2).
    extra_qid = client.post("/api/questions/import", json={
        "category": "Redis", "question_text": "快照后新增错题", "reference_answer": "新答案",
    }).json()["id"]
    with sessions() as db:
        db.add(models.WrongBook(
            question_id=extra_qid, wrong_count=1, last_user_answer="错答2",
            error_reason="遗漏要点", mastery="learning",
        ))
        db.commit()
    assert len(client.get("/api/wrong-book").json()) == 2

    # Restore to a fresh directory, switch app to the restored DB + fresh root, remove original DB,
    # and confirm wrong-book data and PDF export regenerate cleanly from the restored database.
    restored_dir = tmp_path / "restored"
    restore_snapshot(snapshot_dir, restored_dir)
    assert not list(restored_dir.rglob("*.pdf"))
    restored_db = restored_dir / "interview_memory.db"
    assert restored_db.is_file()

    restored_root = tmp_path / "restored_root"
    (restored_root / "data").mkdir(parents=True)
    restored_engine = create_engine(
        "sqlite:///" + restored_db.as_posix(),
        connect_args={"check_same_thread": False},
    )
    restored_sessions = sessionmaker(bind=restored_engine, autoflush=False)

    def restored_dependency():
        with restored_sessions() as db:
            yield db

    try:
        appmod.app.dependency_overrides[get_db] = restored_dependency
        monkeypatch.setattr(appmod, "BASE_DIR", str(restored_root))
        with sessions() as db:
            original_engine = db.get_bind()
        original_engine.dispose()
        db_path.unlink()
        assert not db_path.exists()

        restored_pdf = restored_root / "data" / "wrong_book_export.pdf"
        assert not restored_pdf.exists()
        assert client.get("/data/wrong_book_export.pdf").status_code == 404

        wb_rows = client.get("/api/wrong-book").json()
        assert len(wb_rows) == 1
        assert wb_rows[0]["question_id"] == qid
        assert wb_rows[0]["question_text"] == "无分类错题 PDF 测试"

        regen = client.get("/api/wrong-book/export-pdf")
        assert regen.status_code == 200 and regen.json()["count"] == 1
        assert restored_pdf.is_file()
        regen_bytes = restored_pdf.read_bytes()
        assert regen_bytes.startswith(b"%PDF")
        assert re.search(rb"/Type\s*/Page\b", regen_bytes)
    finally:
        restored_engine.dispose()
