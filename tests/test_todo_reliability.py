"""待办更新、专注计时和重复请求的隔离回归。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import event

from backend import models, todo_routes


@pytest.fixture
def todos(cross_backend_db):
    _, sessions = cross_backend_db
    app = FastAPI()
    app.include_router(todo_routes.router)

    def database():
        with sessions() as db:
            yield db

    app.dependency_overrides[todo_routes.get_db] = database
    with TestClient(app) as client:
        tid = client.post("/api/todos", json={"title": "计划"}).json()["id"]
        yield client, sessions, f"/api/todos/{tid}", tid


@pytest.mark.parametrize("field, limit", [("title", 300), ("category", 100)])
def test_todo_text_limits_apply_to_create_and_update(todos, field, limit):
    client, _, url, _ = todos
    value = "学" * limit
    invalid = {field: value + "习"}
    assert client.post("/api/todos", json={"title": "计划", **invalid}).status_code == 422
    assert client.put(url, json=invalid).status_code == 422
    assert client.put(url, json={field: f" {value} "}).json()[field] == value


def test_repeating_done_keeps_timestamp_until_reopened(todos, monkeypatch):
    client, _, url, _ = todos
    first = datetime(2026, 4, 5, 9)
    later = first + timedelta(days=1)
    monkeypatch.setattr(todo_routes, "utcnow_naive", lambda: first)
    assert client.put(url, json={"done": True}).json()["done_at"] == first.isoformat()
    monkeypatch.setattr(todo_routes, "utcnow_naive", lambda: later)
    repeated = client.put(url, json={"done": True, "note": "补充"}).json()
    assert repeated["done_at"] == first.isoformat()
    assert repeated["note"] == "补充"
    assert client.put(url, json={"done": False}).json()["done_at"] == ""
    assert client.put(url, json={"done": True}).json()["done_at"] == later.isoformat()


def test_deleted_todo_cannot_be_edited_or_started(todos):
    client, sessions, url, tid = todos
    assert client.delete(url).status_code == 200
    assert client.delete(url).status_code == 404
    assert client.put(url, json={"title": "修改"}).status_code == 404
    assert client.post(url + "/focus/start").status_code == 404
    with sessions() as db:
        assert db.get(models.Todo, tid).title == "计划"
        assert db.query(models.FocusSession).count() == 0


def test_invalid_session_id_cannot_stop_another_session(todos):
    client, sessions, url, _ = todos
    sid = client.post(url + "/focus/start").json()["id"]
    assert client.post(url + "/focus/stop?session_id=0").status_code == 422
    with sessions() as db:
        assert not db.get(models.FocusSession, sid).completed


def test_stop_skips_abandoned_break_completed_and_missing_start(todos):
    client, sessions, url, tid = todos
    sid = client.post(url + "/focus/start").json()["id"]
    now = datetime.now()
    with sessions.begin() as db:
        for kind, completed, start, end in (
            ("focus", False, now - timedelta(minutes=25), now),
            ("break", False, now, None),
            ("pomodoro", True, now, None),
            ("focus", False, None, None),
        ):
            db.add(models.FocusSession(todo_id=tid, kind=kind, started_at=start,
                                       ended_at=end, completed=completed))
    assert client.post(url + "/focus/stop").json()["id"] == sid
    assert client.post(url + "/focus/stop").status_code == 404
    with sessions() as db:
        assert db.query(models.FocusSession).filter_by(completed=True).count() == 2


@pytest.mark.parametrize("kind", ["focus", "pomodoro"])
@pytest.mark.parametrize("minutes", [-5, 12])
def test_elapsed_time_is_nonnegative_in_both_clock_domains(todos, kind, minutes, monkeypatch):
    client, sessions, url, tid = todos
    utc = datetime(2026, 4, 5, 6)
    zone = timezone(timedelta(hours=8))
    local = utc.replace(tzinfo=timezone.utc).astimezone(zone)
    monkeypatch.setattr(todo_routes, "local_now", lambda: local)
    monkeypatch.setattr(todo_routes, "utcnow_naive", lambda: utc)
    now = local.replace(tzinfo=None) if kind == "focus" else utc
    started = now - timedelta(minutes=minutes)
    with sessions.begin() as db:
        db.add(models.FocusSession(todo_id=tid, kind=kind, started_at=started, completed=False))
    result = client.post(url + "/focus/stop").json()
    assert result["actual_minutes"] == max(0, minutes)
    with sessions() as db:
        assert db.get(models.FocusSession, result["id"]).ended_at == max(started, now)


def test_two_stop_requests_only_settle_once(todos):
    client, sessions, url, tid = todos
    sid = client.post(url + "/focus/start").json()["id"]
    gate = Barrier(2)
    engine = sessions.kw["bind"]

    def before_update(conn, cursor, statement, parameters, context, executemany):
        if statement.lower().startswith("update focus_sessions "):
            gate.wait(timeout=5)

    def stop(_):
        with sessions() as db:
            try:
                todo_routes.focus_stop(tid, sid, db)
                return 200
            except HTTPException as exc:
                return exc.status_code

    event.listen(engine, "before_cursor_execute", before_update)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(pool.map(stop, range(2))) == [200, 404]
    finally:
        event.remove(engine, "before_cursor_execute", before_update)


@pytest.mark.parametrize("started_at, stopped_at, minutes", [
    ("2026-03-08T01:50", "2026-03-08T03:10-04:00", 20),
    ("2026-11-01T00:50", "2026-11-01T01:10-05:00", 80),
    ("2026-11-01T01:50", "2026-11-01T01:10-05:00", 20),
])
@pytest.mark.parametrize("kind", ["focus", "pomodoro"])
def test_focus_stop_measures_elapsed_time_across_dst(todos, monkeypatch, started_at, stopped_at, minutes, kind):
    client, sessions, url, tid = todos
    zone = ZoneInfo("America/New_York")
    start = datetime.fromisoformat(started_at).replace(tzinfo=zone, fold=0)
    stop = datetime.fromisoformat(stopped_at).astimezone(zone)
    monkeypatch.setenv("APP_TIMEZONE", zone.key)
    monkeypatch.setattr(todo_routes, "local_now", lambda: stop)
    if kind == "pomodoro":
        monkeypatch.setattr(todo_routes, "utcnow_naive", lambda: start.astimezone(timezone.utc).replace(tzinfo=None))
        sid = client.post(url + "/focus/start").json()["id"]
        monkeypatch.setattr(todo_routes, "utcnow_naive", lambda: stop.astimezone(timezone.utc).replace(tzinfo=None))
        expected_end = stop.astimezone(timezone.utc)
    else:
        with sessions.begin() as db:
            row = models.FocusSession(todo_id=tid, kind=kind, started_at=start.replace(tzinfo=None), completed=False)
            db.add(row)
            db.flush()
            sid = row.id
        expected_end = stop
    assert client.post(url + "/focus/stop").json() == {"id": sid, "actual_minutes": minutes}
    with sessions() as db:
        assert db.get(models.FocusSession, sid).ended_at == expected_end.replace(tzinfo=None)


def test_second_fold_keeps_first_hour_sessions_without_including_future_rows(todos, monkeypatch):
    from backend import app

    _, sessions, _, tid = todos
    zone = ZoneInfo("America/New_York")
    monkeypatch.setenv("APP_TIMEZONE", zone.key)
    now = datetime(2026, 11, 1, 1, 50, tzinfo=zone, fold=0)
    monkeypatch.setattr(app, "local_now", lambda: now)
    monkeypatch.setattr(todo_routes, "utcnow_naive", lambda: now.astimezone(timezone.utc).replace(tzinfo=None))
    with sessions() as db:
        app.pomodoro_complete(app.PomodoroCompleteIn(minutes=20), db)
        sid = todo_routes.focus_start(tid, 20, db)["id"]
        assert app.pomodoro_stats(db)["today"] == {"minutes": 20, "count": 1}
        now = datetime(2026, 11, 1, 1, 10, tzinfo=zone, fold=1)
        assert todo_routes.focus_stop(tid, sid, db)["actual_minutes"] == 20
        app.pomodoro_complete(app.PomodoroCompleteIn(minutes=20), db)
        for kind, start, end in (
            ("focus", "02:00", "02:05"),
            ("focus", "01:55", "02:05"),
            ("pomodoro", "06:11", "06:16"),
        ):
            db.add(models.FocusSession(kind=kind, completed=True, actual_minutes=5,
                                       started_at=datetime.fromisoformat("2026-11-01T" + start),
                                       ended_at=datetime.fromisoformat("2026-11-01T" + end)))
        db.commit()
        assert app.pomodoro_stats(db)["today"] == {"minutes": 60, "count": 3}
        summary = app.growth_summary(db)
        assert summary["focus_minutes_total"] == 60
        assert summary["report"]["week"]["focus_minutes"] == 60
        assert summary["report"]["month"]["focus_minutes"] == 60
