"""Tests for mastery (斩题), filtered queries, practice exclusion, and review anti-avalanche cap."""
from datetime import timedelta

from fastapi.testclient import TestClient

from backend import app as api, models
from backend.db import get_db
from backend.timeutil import utcnow_naive


def _client_for(sessions):
    def _get():
        db = sessions()
        try:
            yield db
        finally:
            db.close()

    api.app.dependency_overrides[get_db] = _get
    return TestClient(api.app)


def test_mastery_crud_and_filters(cross_backend_db):
    engine, sessions = cross_backend_db
    with sessions() as db:
        q1 = models.Question(category="C++", difficulty=2, question_text="Q1 vtable", reference_answer="A1")
        q2 = models.Question(category="C++", difficulty=3, question_text="Q2 RAII", reference_answer="A2")
        q3 = models.Question(category="CUDA", difficulty=4, question_text="Q3 warp", reference_answer="A3")
        db.add_all([q1, q2, q3])
        db.flush()
        db.add(models.WrongBook(question_id=q2.id, wrong_count=2, mastery="reviewing"))
        db.commit()
        q1_id, q2_id, q3_id = q1.id, q2.id, q3.id

    client = _client_for(sessions)
    try:
        # Mark q1 mastered (idempotent)
        r = client.post(f"/api/mastered/{q1_id}")
        assert r.status_code == 200 and r.json()["mastered"] is True and r.json()["mastered_count"] == 1
        r_dup = client.post(f"/api/mastered/{q1_id}")
        assert r_dup.status_code == 200 and r_dup.json()["mastered_count"] == 1

        # 404 on missing question
        assert client.post("/api/mastered/999999").status_code == 404

        # Category detail reports mastered_count
        cats = {c["name"]: c for c in client.get("/api/categories/detail").json()}
        assert cats["C++"]["count"] == 2 and cats["C++"]["mastered_count"] == 1
        assert cats["CUDA"]["mastered_count"] == 0

        # Question detail returns is_mastered
        assert client.get(f"/api/question/{q1_id}").json()["is_mastered"] is True
        assert client.get(f"/api/question/{q2_id}").json()["is_mastered"] is False

        # /api/questions?mastery= filtering
        assert client.get("/api/questions?category=C%2B%2B&mastery=all").json()["total"] == 2
        unm = client.get("/api/questions?category=C%2B%2B&mastery=unmastered").json()
        assert unm["total"] == 1 and unm["items"][0]["id"] == q2_id
        mast = client.get("/api/questions?category=C%2B%2B&mastery=mastered").json()
        assert mast["total"] == 1 and mast["items"][0]["id"] == q1_id
        wrg = client.get("/api/questions?mastery=wrong").json()
        assert wrg["total"] == 1 and wrg["items"][0]["id"] == q2_id

        # Practice next excludes mastered question q1
        for _ in range(5):
            pn = client.get("/api/practice/next?category=C%2B%2B&mode=random")
            assert pn.status_code == 200
            assert pn.json()["id"] == q2_id

        # Master q2 as well -> practice pool exhausted returns helpful 404
        client.post(f"/api/mastered/{q2_id}")
        exhausted = client.get("/api/practice/next?category=C%2B%2B&mode=random")
        assert exhausted.status_code == 404 and "全部斩完" in exhausted.json()["detail"]

        # Master q3 and age q1 by 10 days -> batch restore older_than_days=7 restores only q1
        client.post(f"/api/mastered/{q3_id}")
        with sessions() as db:
            row = db.query(models.QuestionMastery).filter_by(question_id=q1_id).first()
            row.mastered_at = utcnow_naive() - timedelta(days=10)
            db.commit()
        rest = client.post("/api/mastered/restore", json={"older_than_days": 7}).json()
        assert rest["restored"] == 1 and rest["mastered_count"] == 2

        # Batch restore remaining C++ (q2)
        rest_cpp = client.post("/api/mastered/restore", json={"category": "C++"}).json()
        assert rest_cpp["restored"] == 1 and rest_cpp["mastered_count"] == 1

        # Single delete q3
        d = client.delete(f"/api/mastered/{q3_id}").json()
        assert d["mastered"] is False and d["mastered_count"] == 0
    finally:
        api.app.dependency_overrides.clear()


def test_review_cap_ordering_and_unmaster_on_forget(cross_backend_db):
    engine, sessions = cross_backend_db
    now = utcnow_naive()
    with sessions() as db:
        q1 = models.Question(category="CUDA", difficulty=3, question_text="R1", reference_answer="A1")
        q2 = models.Question(category="CUDA", difficulty=3, question_text="R2", reference_answer="A2")
        q3 = models.Question(category="CUDA", difficulty=3, question_text="R3", reference_answer="A3")
        db.add_all([q1, q2, q3])
        db.flush()
        db.add_all([
            models.ReviewSchedule(question_id=q1.id, stage=3, next_review_at=now - timedelta(hours=3), status="pending", review_count=2, version=0),
            models.ReviewSchedule(question_id=q2.id, stage=1, next_review_at=now - timedelta(hours=1), status="pending", review_count=0, version=0),
            models.ReviewSchedule(question_id=q3.id, stage=2, next_review_at=now - timedelta(hours=2), status="pending", review_count=1, version=0),
            models.QuestionMastery(question_id=q2.id, mastered_at=now),
        ])
        db.commit()
        q1_id, q2_id, q3_id = q1.id, q2.id, q3.id

    client = _client_for(sessions)
    try:
        # Limit=2 returns weakest stages first (q2 stage 1, q3 stage 2) and sets total due header=3
        r = client.get("/api/review/due?limit=2")
        assert r.status_code == 200
        assert r.headers.get("X-Review-Total-Due") == "3"
        assert [item["question_id"] for item in r.json()] == [q2_id, q3_id]

        # Remembering q1 at stage 3 -> advances to stage 4 -> suggest_master=True
        fb1 = client.post(f"/api/review/{q1_id}", json={"remembered": True}).json()
        assert fb1["stage"] == 4 and fb1["suggest_master"] is True

        # Forgetting q2 automatically un-masters it
        assert client.get(f"/api/question/{q2_id}").json()["is_mastered"] is True
        fb2 = client.post(f"/api/review/{q2_id}", json={"remembered": False}).json()
        assert fb2["suggest_master"] is False
        assert client.get(f"/api/question/{q2_id}").json()["is_mastered"] is False
    finally:
        api.app.dependency_overrides.clear()
