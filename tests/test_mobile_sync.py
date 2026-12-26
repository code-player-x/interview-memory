"""Mobile discovery, Bearer token auth, Capacitor CORS/origin boundary, and study progress sync tests."""
import json
import os
import sqlite3
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from sqlalchemy.dialects import mysql

from backend import app as api, models
from backend.db import get_db
from backend.timeutil import local_now, utcnow_naive
from backend.web_boundary import (
    MOBILE_APP_ORIGINS,
    WebBoundary,
    auth_is_configured,
    issue_mobile_token,
    verify_app_credentials,
    verify_mobile_token,
)

PROJECT = Path(__file__).resolve().parents[1]


def _override_db(sessions):
    def _get():
        db = sessions()
        try:
            yield db
        finally:
            db.close()

    return _get


def test_mobile_ping_and_health_without_auth(cross_backend_db, monkeypatch, tmp_path):
    engine, sessions = cross_backend_db
    monkeypatch.setenv("APP_AUTH_USER", "")
    monkeypatch.setenv("APP_AUTH_PASSWORD", "")

    now = utcnow_naive()
    with sessions() as db:
        q1 = models.Question(question_text="Q1 Redis", category="Redis", reference_answer="A1")
        q2 = models.Question(question_text="Q2 MySQL", category="MySQL", reference_answer="A2")
        db.add_all([q1, q2])
        db.flush()

        db.add(models.WrongBook(question_id=q1.id, wrong_count=2, mastery="reviewing"))
        # 1 due pending, 1 future pending, 1 done, 1 orphaned due (must be excluded to match /api/review/due)
        db.add_all([
            models.ReviewSchedule(
                question_id=q1.id, stage=1, status="pending",
                next_review_at=now - timedelta(hours=1), review_count=0,
            ),
            models.ReviewSchedule(
                question_id=q2.id, stage=2, status="pending",
                next_review_at=now + timedelta(days=2), review_count=1,
            ),
            models.ReviewSchedule(
                question_id=999999, stage=1, status="pending",
                next_review_at=now - timedelta(hours=2), review_count=0,
            ),
        ])
        db.add(models.Submission(question_id=q1.id, user_answer="ans", is_correct=True, judge_by="exact"))
        db.add(models.QuestionNote(question_id=q1.id, content="note 1"))
        db.add_all([
            models.Todo(title="open-1", done=False, deleted=False),
            models.Todo(title="open-2", done=False, deleted=False),
            models.Todo(title="done-1", done=True, deleted=False),
            models.Todo(title="deleted-1", done=False, deleted=True),
        ])
        db.commit()

    api.app.dependency_overrides[get_db] = _override_db(sessions)
    try:
        with TestClient(api.app) as client:
            ping = client.get("/api/mobile/ping")
            assert ping.status_code == 200
            ping_data = ping.json()
            assert ping_data["ok"] is True
            assert ping_data["service"] == "interview-memory"
            assert ping_data["version"] == "1.1.0"
            assert ping_data["auth_required"] is False
            assert ping_data["server_time"].endswith("Z")

            login = client.post("/api/mobile/login", json={})
            assert login.status_code == 200
            assert login.json() == {
                "ok": True,
                "auth_required": False,
                "token": "",
                "expires_at": None,
            }

            due_items = client.get("/api/review/due").json()
            health = client.get("/api/mobile/health")
            assert health.status_code == 200
            h = health.json()
            assert h["ok"] is True
            assert h["service"] == "interview-memory"
            assert h["version"] == "1.1.0"
            assert h["auth_required"] is False
            assert h["server_time"].endswith("Z")
            assert h["db_backend"] == engine.dialect.name
            assert h["articles_available"] is True
            assert h["counts"] == {
                "questions": 2,
                "wrong_book": 1,
                "review_due": len(due_items),
                "submissions": 1,
                "notes": 1,
                "mastered": 0,
                "todos_open": 2,
            }
            assert h["counts"]["review_due"] == 1

            monkeypatch.setenv("ARTICLES_BOOK_DIR", str(tmp_path / "does-not-exist"))
            health_no_articles = client.get("/api/mobile/health")
            assert health_no_articles.status_code == 200
            assert health_no_articles.json()["articles_available"] is False
    finally:
        api.app.dependency_overrides.pop(get_db, None)


def test_mobile_login_and_bearer_auth_via_web_boundary(cross_backend_db, monkeypatch):
    _engine, sessions = cross_backend_db
    monkeypatch.setenv("APP_AUTH_USER", "mobile_user")
    monkeypatch.setenv("APP_AUTH_PASSWORD", "strong-pass-123")
    monkeypatch.setenv("MOBILE_TOKEN_SECRET", "pepper-secret")

    assert auth_is_configured() is True
    assert verify_app_credentials("mobile_user", "strong-pass-123") is True
    assert verify_app_credentials("mobile_user", "wrong") is False
    assert verify_app_credentials("other", "strong-pass-123") is False

    # Build a CORS + WebBoundary stack matching production ordering
    protected_app = CORSMiddleware(
        WebBoundary(api.app, origins=MOBILE_APP_ORIGINS),
        allow_origins=list(MOBILE_APP_ORIGINS),
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Device-Name"],
    )

    api.app.dependency_overrides[get_db] = _override_db(sessions)
    try:
        with TestClient(protected_app) as client:
            # Public mobile endpoints do not require auth
            ping = client.get("/api/mobile/ping", headers={"Origin": "http://localhost"})
            assert ping.status_code == 200
            assert ping.json()["auth_required"] is True
            assert ping.headers.get("access-control-allow-origin") == "http://localhost"

            # Protected endpoints reject unauthenticated requests AND still include CORS header for Capacitor
            for path in ("/api/questions", "/api/sync/progress", "/api/mobile/health"):
                r = client.get(path, headers={"Origin": "http://localhost"})
                assert r.status_code == 401
                assert r.headers.get("access-control-allow-origin") == "http://localhost"

            # Wrong credentials -> 401
            bad_login = client.post(
                "/api/mobile/login",
                headers={"Origin": "http://localhost"},
                json={"username": "mobile_user", "password": "wrong-password", "device_name": "Pixel"},
            )
            assert bad_login.status_code == 401
            assert bad_login.json()["detail"] == "用户名或密码错误"

            # Correct credentials -> Bearer token
            good_login = client.post(
                "/api/mobile/login",
                headers={"Origin": "http://localhost"},
                json={"username": "mobile_user", "password": "strong-pass-123", "device_name": "Pixel"},
            )
            assert good_login.status_code == 200
            body = good_login.json()
            assert body["ok"] is True
            assert body["auth_required"] is True
            token = body["token"]
            assert token.startswith("im1.")
            assert len(token.split(".")) == 3
            assert body["expires_at"].endswith("Z")
            assert verify_mobile_token(token) is True

            # Valid Bearer token works on protected GET & PUT endpoints
            auth_headers = {"Authorization": f"Bearer {token}", "Origin": "http://localhost"}
            assert client.get("/api/questions", headers=auth_headers).status_code == 200
            assert client.get("/api/sync/progress", headers=auth_headers).status_code == 200
            assert client.get("/api/mobile/health", headers=auth_headers).status_code == 200
            put_res = client.put(
                "/api/sync/progress/mobile_cursor",
                headers=auth_headers,
                json={"payload": {"page": 2}, "device_name": "Pixel"},
            )
            assert put_res.status_code == 200
            assert put_res.json()["version"] == 1

            # Tampered signature -> 401
            parts = token.split(".")
            tampered_sig = parts[2][:-1] + ("0" if parts[2][-1] != "0" else "1")
            tampered_token = f"{parts[0]}.{parts[1]}.{tampered_sig}"
            assert verify_mobile_token(tampered_token) is False
            assert client.get("/api/questions", headers={"Authorization": f"Bearer {tampered_token}"}).status_code == 401

            # Tampered payload -> 401
            tampered_payload = f"{parts[0]}.{parts[1]}A.{parts[2]}"
            assert verify_mobile_token(tampered_payload) is False
            assert client.get("/api/questions", headers={"Authorization": f"Bearer {tampered_payload}"}).status_code == 401

            # Expired token -> 401
            expired_token, _ = issue_mobile_token("mobile_user", ttl_seconds=-5)
            assert verify_mobile_token(expired_token) is False
            assert client.get("/api/questions", headers={"Authorization": f"Bearer {expired_token}"}).status_code == 401

            # Malformed tokens -> 401
            for bad in ("", "garbage", "im1.onlytwo", "im2.abc." + "0" * 64):
                assert verify_mobile_token(bad) is False
                assert client.get("/api/questions", headers={"Authorization": f"Bearer {bad}"}).status_code == 401

            # Basic auth still works alongside Bearer auth
            basic_res = client.get("/api/questions", auth=("mobile_user", "strong-pass-123"))
            assert basic_res.status_code == 200

            # Disallowed origin still gets 403 even with valid Bearer token
            evil_res = client.put(
                "/api/sync/progress/mobile_cursor",
                headers={"Authorization": f"Bearer {token}", "Origin": "https://evil.example"},
                json={"payload": {"page": 3}},
            )
            assert evil_res.status_code == 403

        # Password rotation immediately invalidates previously issued tokens
        monkeypatch.setenv("APP_AUTH_PASSWORD", "rotated-password-456")
        assert verify_mobile_token(token) is False
        rotated_app = WebBoundary(api.app, origins=MOBILE_APP_ORIGINS)
        with TestClient(rotated_app) as client:
            assert client.get("/api/questions", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    finally:
        api.app.dependency_overrides.pop(get_db, None)


def test_capacitor_origins_allowed_and_evil_origin_blocked(cross_backend_db):
    _engine, sessions = cross_backend_db
    api.app.dependency_overrides[get_db] = _override_db(sessions)
    try:
        with TestClient(api.app) as client:
            for origin in MOBILE_APP_ORIGINS:
                preflight = client.options(
                    "/api/sync/progress/study_cursor",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "PUT",
                        "Access-Control-Request-Headers": "Content-Type, Authorization, X-Device-Name",
                    },
                )
                assert preflight.status_code == 200, f"Preflight failed for {origin}: {preflight.text}"
                assert preflight.headers.get("access-control-allow-origin") == origin
                allow_headers = preflight.headers.get("access-control-allow-headers", "").lower()
                assert "authorization" in allow_headers
                assert "x-device-name" in allow_headers

                put_res = client.put(
                    "/api/sync/progress/cap_origin",
                    headers={"Origin": origin, "X-Device-Name": "Android-Test"},
                    json={"payload": {"origin": origin}},
                )
                assert put_res.status_code == 200
                assert put_res.headers.get("access-control-allow-origin") == origin

                post_res = client.post(
                    "/api/mobile/login",
                    headers={"Origin": origin},
                    json={},
                )
                assert post_res.status_code == 200
                assert post_res.headers.get("access-control-allow-origin") == origin

            for evil_origin in (
                "https://evil.example",
                "http://localhost:3000",
                "http://localhost.evil.example",
            ):
                evil_preflight = client.options(
                    "/api/sync/progress/study_cursor",
                    headers={
                        "Origin": evil_origin,
                        "Access-Control-Request-Method": "PUT",
                    },
                )
                assert evil_preflight.status_code == 400
                assert "access-control-allow-origin" not in evil_preflight.headers

                assert client.put(
                    "/api/sync/progress/cap_origin",
                    headers={"Origin": evil_origin},
                    json={"payload": {"bad": True}},
                ).status_code == 403
                assert client.post(
                    "/api/mobile/login",
                    headers={"Origin": evil_origin},
                    json={},
                ).status_code == 403
                assert client.post(
                    "/api/questions/import",
                    headers={"Origin": evil_origin},
                    json={"question_text": "blocked"},
                ).status_code == 403
    finally:
        api.app.dependency_overrides.pop(get_db, None)


def test_allow_mobile_origins_can_be_disabled_via_env(tmp_path):
    db_path = tmp_path / "disabled_mobile_origins.db"
    env = {
        **os.environ,
        "DATABASE_URL": "sqlite:///" + db_path.as_posix(),
        "SCHEDULER_ENABLED": "0",
        "CORS_ALLOW_ORIGINS": "",
        "ALLOW_MOBILE_ORIGINS": "0",
        "APP_AUTH_USER": "",
        "APP_AUTH_PASSWORD": "",
    }
    code = """
from fastapi.testclient import TestClient
from backend.app import app
with TestClient(app) as client:
    r = client.put('/api/sync/progress/test_scope', headers={'Origin': 'http://localhost'}, json={'payload': {}})
    assert r.status_code == 403, f'Expected 403, got {r.status_code}'
    assert 'access-control-allow-origin' not in r.headers
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_sync_progress_lifecycle_validation_and_limits(cross_backend_db):
    _engine, sessions = cross_backend_db
    with sessions() as db:
        db.add(models.Activity(day=local_now().date(), answered=9, correct=7, wrong=2))
        db.commit()

    api.app.dependency_overrides[get_db] = _override_db(sessions)
    try:
        with TestClient(api.app) as client:
            # Initial state
            initial = client.get("/api/sync/progress")
            assert initial.status_code == 200
            data = initial.json()
            assert data["scopes"] == {}
            assert data["server_time"].endswith("Z")
            assert data["summary"] == {
                "questions": 0,
                "wrong_book": 0,
                "review_due": 0,
                "answered_today": 9,
            }

            # Create scope -> version 1
            r1 = client.put(
                "/api/sync/progress/study_cursor",
                json={
                    "payload": {"category": "Redis", "index": 4},
                    "device_name": "Pixel 8",
                    "client_updated_at": "2026-12-22T12:00:00Z",
                },
            )
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["scope_key"] == "study_cursor"
            assert b1["payload"] == {"category": "Redis", "index": 4}
            assert b1["device_name"] == "Pixel 8"
            assert b1["version"] == 1
            assert b1["updated_at"].endswith("Z")

            # Update scope -> version 2 (and X-Device-Name fallback)
            r2 = client.put(
                "/api/sync/progress/study_cursor",
                headers={"X-Device-Name": "Desktop Browser"},
                json={"payload": {"category": "Redis", "index": 5}},
            )
            assert r2.status_code == 200
            b2 = r2.json()
            assert b2["version"] == 2
            assert b2["device_name"] == "Desktop Browser"
            assert b2["payload"] == {"category": "Redis", "index": 5}

            # Second scope
            r_other = client.put(
                "/api/sync/progress/wrong-book_01",
                json={"payload": {"filter": "reviewing"}, "device_name": "Phone"},
            )
            assert r_other.status_code == 200
            assert r_other.json()["version"] == 1

            # GET returns both scopes
            fetched = client.get("/api/sync/progress").json()
            assert set(fetched["scopes"].keys()) == {"study_cursor", "wrong-book_01"}
            assert fetched["scopes"]["study_cursor"]["version"] == 2
            assert fetched["scopes"]["study_cursor"]["payload"] == {"category": "Redis", "index": 5}
            assert fetched["scopes"]["wrong-book_01"]["version"] == 1

            # DELETE removes target scope only; repeated DELETE is idempotent
            d1 = client.delete("/api/sync/progress/study_cursor")
            assert d1.status_code == 200
            assert d1.json() == {"ok": True, "scope_key": "study_cursor"}
            d2 = client.delete("/api/sync/progress/study_cursor")
            assert d2.status_code == 200
            assert d2.json() == {"ok": True, "scope_key": "study_cursor"}

            after_del = client.get("/api/sync/progress").json()
            assert list(after_del["scopes"].keys()) == ["wrong-book_01"]

            # Invalid scope_key rejection (422)
            for bad_key in ("UpperCase", "bad.dot", "bad space", "bad$key", "a" * 65):
                assert client.put(
                    f"/api/sync/progress/{bad_key}",
                    json={"payload": {}},
                ).status_code == 422
                assert client.delete(f"/api/sync/progress/{bad_key}").status_code == 422

            # Boundary & oversized payload (> 65536 bytes -> 413)
            # '{"d":"' + 'x'*N + '"}' has length 8 + N
            exact_ok = {"d": "x" * (65536 - 8)}
            assert len(json.dumps(exact_ok, separators=(",", ":")).encode("utf-8")) == 65536
            assert client.put(
                "/api/sync/progress/boundary_ok",
                json={"payload": exact_ok},
            ).status_code == 200

            too_big = {"d": "x" * (65536 - 7)}
            assert len(json.dumps(too_big, separators=(",", ":")).encode("utf-8")) == 65537
            assert client.put(
                "/api/sync/progress/boundary_big",
                json={"payload": too_big},
            ).status_code == 413

            # Multi-byte UTF-8 size check (Chinese characters are 3 bytes each)
            utf8_big = {"d": "中" * 22000}
            assert client.put(
                "/api/sync/progress/utf8_big",
                json={"payload": utf8_big},
            ).status_code == 413
    finally:
        api.app.dependency_overrides.pop(get_db, None)


def test_sync_progress_handles_concurrent_insert_integrity_error(cross_backend_db, monkeypatch):
    _engine, sessions = cross_backend_db
    # Seed the row as if another worker committed it right after our initial UPDATE saw 0 rows.
    with sessions() as seed_db:
        seed_db.add(models.StudyProgress(
            scope_key="race_scope",
            payload_json='{"winner":"other"}',
            device_name="Other",
            version=1,
            updated_at=utcnow_naive(),
        ))
        seed_db.commit()

    from sqlalchemy.orm import Query

    orig_update = Query.update
    missed_once = {"done": False}

    def _simulate_initial_miss(self, *args, **kwargs):
        if not missed_once["done"]:
            missed_once["done"] = True
            return 0
        return orig_update(self, *args, **kwargs)

    monkeypatch.setattr(Query, "update", _simulate_initial_miss)

    api.app.dependency_overrides[get_db] = _override_db(sessions)
    try:
        with TestClient(api.app) as client:
            res = client.put(
                "/api/sync/progress/race_scope",
                json={"payload": {"winner": "retry"}, "device_name": "RetryDevice"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["scope_key"] == "race_scope"
            assert data["payload"] == {"winner": "retry"}
            assert data["device_name"] == "RetryDevice"
            assert data["version"] == 2
    finally:
        api.app.dependency_overrides.pop(get_db, None)


def test_study_progress_schema_and_legacy_db_migration(tmp_path):
    # Verify MySQL dialect compiles payload_json to MEDIUMTEXT (handles full 65536 bytes)
    assert models.StudyProgress.payload_json.type.compile(dialect=mysql.dialect()) == "MEDIUMTEXT"

    # Simulate an existing SQLite database created before StudyProgress existed
    db_path = tmp_path / "legacy_before_sync.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE questions (id INTEGER PRIMARY KEY, question_text TEXT NOT NULL)"
        )
        conn.commit()
    finally:
        conn.close()

    env = {
        **os.environ,
        "DATABASE_URL": "sqlite:///" + db_path.as_posix(),
        "SCHEDULER_ENABLED": "0",
    }
    code = """
from sqlalchemy import inspect
from backend.db import engine, init_db
init_db()
inspector = inspect(engine)
assert inspector.has_table('study_progress')
cols = {c['name'] for c in inspector.get_columns('study_progress')}
assert {'id', 'scope_key', 'payload_json', 'device_name', 'version', 'updated_at'}.issubset(cols)
engine.dispose()
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_sync_progress_answered_today_uses_business_timezone(cross_backend_db, monkeypatch):
    from datetime import datetime, timezone
    from backend import sync_routes

    _engine, sessions = cross_backend_db
    host_today = date.today()
    business_day = host_today + timedelta(days=1)
    with sessions() as db:
        db.add(models.Activity(day=host_today, answered=2, correct=1, wrong=1))
        db.add(models.Activity(day=business_day, answered=11, correct=8, wrong=3))
        db.commit()

    monkeypatch.setattr(
        sync_routes,
        "local_now",
        lambda: datetime(
            business_day.year, business_day.month, business_day.day, 0, 30, tzinfo=timezone.utc
        ),
    )
    api.app.dependency_overrides[get_db] = _override_db(sessions)
    try:
        with TestClient(api.app) as client:
            res = client.get("/api/sync/progress")
            assert res.status_code == 200
            assert res.json()["summary"]["answered_today"] == 11
    finally:
        api.app.dependency_overrides.pop(get_db, None)
