"""Run only on a temporary SQLite database, with no web server."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Event

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.models import StudyProgress
from backend.sync_routes import (
    MAX_PROGRESS_PAYLOAD_BYTES, ProgressPutIn, _serialize_progress_row, put_sync_progress,
)


@pytest.fixture
def progress_engine(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'progress.db').as_posix()}")
    try:
        StudyProgress.__table__.create(engine)
        yield engine
    finally:
        engine.dispose()


def _put(engine, payload, name="phone"):
    request = Request({"type": "http", "headers": []})
    with Session(engine) as db:
        body = ProgressPutIn(payload=payload, device_name=name)
        return put_sync_progress("memorize", body, request, db)


@pytest.mark.parametrize("payload,name", [
    ({"a": "\ud83d"}, "phone"),
    ({"a": 1}, "device\ud83d"),
])
def test_invalid_utf8_cannot_replace_progress(progress_engine, payload, name):
    before = _put(progress_engine, {"a": 2})
    with pytest.raises(HTTPException) as caught:
        _put(progress_engine, payload, name)
    assert caught.value.status_code == 422
    with Session(progress_engine) as db:
        assert _serialize_progress_row(db.query(StudyProgress).one()) == before


def test_progress_limit_counts_utf8_bytes_without_dropping_previous_version(progress_engine):
    size = MAX_PROGRESS_PAYLOAD_BYTES - len(b'{"a":""}')
    text = "🚀" * (size // 4) + "a" * (size % 4)
    before = _put(progress_engine, {"a": text})
    assert before["payload"] == {"a": text}
    with pytest.raises(HTTPException) as caught:
        _put(progress_engine, {"a": text + "a"})
    assert caught.value.status_code == 413
    with Session(progress_engine) as db:
        assert _serialize_progress_row(db.query(StudyProgress).one()) == before


@pytest.mark.parametrize("raw", ['{"a":NaN}', '{"a":1e309}', r'{"a":"\ud83d"}'])
def test_one_unrenderable_legacy_payload_does_not_break_the_response(raw):
    row = StudyProgress(scope_key="memorize", payload_json=raw, version=4)
    response = _serialize_progress_row(row)
    JSONResponse(response)
    assert response["payload"] == {}
    assert row.payload_json == raw


@pytest.mark.parametrize("existing", [False, True])
def test_late_write_keeps_version_and_timestamp_in_commit_order(progress_engine, existing):
    if existing:
        _put(progress_engine, {"qid": 1})
    waiting, release = Event(), Event()

    @event.listens_for(progress_engine, "before_cursor_execute")
    def pause_first_update(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("UPDATE study_progress") and not waiting.is_set():
            waiting.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(_put, progress_engine, {"qid": 2}, "first")
        try:
            assert waiting.wait(5)
            early = _put(progress_engine, {"qid": 3}, "second")
        finally:
            release.set()
        late = pending.result(timeout=5)

    assert late["version"] == early["version"] + 1
    assert late["payload"] == {"qid": 2}
    assert datetime.fromisoformat(late["updated_at"].rstrip("Z")) >= datetime.fromisoformat(
        early["updated_at"].rstrip("Z")
    )
    with Session(progress_engine) as db:
        assert _serialize_progress_row(db.query(StudyProgress).one()) == late
