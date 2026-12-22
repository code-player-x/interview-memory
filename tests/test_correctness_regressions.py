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
