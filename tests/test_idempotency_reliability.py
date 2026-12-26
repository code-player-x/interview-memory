"""请求回放和租约恢复使用独立连接验证。"""
import asyncio
from datetime import datetime, timedelta

import pytest
from fastapi import HTTPException
from pydantic import BaseModel
from sqlalchemy import event
from sqlalchemy.exc import OperationalError

from backend import idempotency as idem


class Payload(BaseModel):
    request_id: str
    user_answer: str = "answer"


@pytest.mark.parametrize("attempt", ["replay", "different", "busy"])
def test_replay_or_conflict_releases_database_before_http_response(cross_backend_db, attempt):
    engine, sessions = cross_backend_db
    payload = Payload(request_id="same")
    with sessions() as owner:
        claim, _ = idem.begin_request(owner, "answer", payload)
        if attempt != "busy":
            idem.finish_request(owner, claim, {"ok": True})
            owner.commit()

    # 保持第一个请求的 Session 打开，模拟响应尚未发送完毕。
    with sessions() as replay, sessions() as unrelated:
        if engine.dialect.name == "sqlite":
            unrelated.connection().exec_driver_sql("PRAGMA busy_timeout=200")
        if attempt == "replay":
            assert idem.begin_request(replay, "answer", payload) == (None, {"ok": True})
        else:
            if attempt == "different":
                payload.user_answer = "other"
            with pytest.raises(HTTPException) as exc:
                idem.begin_request(replay, "answer", payload)
            assert exc.value.status_code == 409
        other, _ = idem.begin_request(unrelated, "answer", Payload(request_id="unrelated"))
        assert other is not None
        assert not replay.in_transaction()


@pytest.mark.parametrize("step", ["claim", "renew", "takeover"])
def test_lease_writes_rolled_back_if_commit_fails(cross_backend_db, monkeypatch, step):
    engine, sessions = cross_backend_db
    payload = Payload(request_id="interrupted")
    origin = now = datetime(2026, 6, 1)
    monkeypatch.setattr(idem, "_utcnow", lambda: now)
    if step != "claim":
        with sessions() as first:
            claim, _ = idem.begin_request(first, "answer", payload)
        now += timedelta(minutes=1) if step == "renew" else idem.LEASE_DURATION

    def fail_commit(connection):
        raise OperationalError("COMMIT", {}, RuntimeError("offline"))

    event.listen(engine, "commit", fail_commit)
    try:
        with pytest.raises(OperationalError):
            if step == "renew":
                idem._renew_request(engine, claim)
            else:
                with sessions() as owner:
                    idem.begin_request(owner, "answer", payload)
    finally:
        event.remove(engine, "commit", fail_commit)

    with sessions() as retry:
        if step == "claim":
            assert retry.query(idem.AnswerRequest).count() == 0
            assert idem.begin_request(retry, "answer", payload)[0] is not None
        else:
            existing = retry.get(idem.AnswerRequest, claim[0])
            assert existing.token == claim[1]
            assert existing.lease_until == origin + idem.LEASE_DURATION


def test_expired_owner_cannot_finish_release_or_renew_reclaimed_request(cross_backend_db, monkeypatch):
    engine, sessions = cross_backend_db
    payload = Payload(request_id="expired")
    now = datetime(2026, 6, 1)
    monkeypatch.setattr(idem, "_utcnow", lambda: now)
    with sessions() as old, sessions() as current:
        previous, _ = idem.begin_request(old, "quiz", payload)
        now += idem.LEASE_DURATION + timedelta(seconds=1)
        claim, _ = idem.begin_request(current, "quiz", payload)
        assert claim[1] != previous[1]
        assert not idem._renew_request(engine, previous)
        with pytest.raises(HTTPException) as exc:
            idem.finish_request(old, previous, {"report": "old"})
        assert exc.value.status_code == 409
        idem.release_request(old, previous)
        idem.finish_request(current, claim, {"report": "current"})
        current.commit()
        assert idem.begin_request(old, "quiz", payload) == (None, {"report": "current"})


def test_failed_rollback_does_not_mask_original_exception(cross_backend_db, monkeypatch):
    _, sessions = cross_backend_db
    payload = Payload(request_id="release")
    with sessions() as owner:
        claim, _ = idem.begin_request(owner, "answer", payload)

        def failed_rollback():
            raise OperationalError("ROLLBACK", {}, RuntimeError("offline"))

        monkeypatch.setattr(owner, "rollback", failed_rollback)
        with pytest.raises(ValueError, match="original"):
            try:
                raise ValueError("original")
            except ValueError:
                idem.release_request(owner, claim)
                raise
    with sessions() as other:
        assert other.get(idem.AnswerRequest, claim[0]).token == claim[1]


def test_lost_lease_cancels_remote_work_after_transient_renewal_error(cross_backend_db, monkeypatch):
    _, sessions = cross_backend_db
    monkeypatch.setattr(idem, "RENEW_INTERVAL_SECONDS", 0.01)
    calls = []

    def renew(engine, claim):
        calls.append(claim)
        if len(calls) == 1:
            raise OperationalError("UPDATE", {}, RuntimeError("offline"))
        return False

    async def check():
        stopped = asyncio.Event()

        async def grade():
            try:
                await asyncio.sleep(5)
            finally:
                stopped.set()

        with sessions() as owner:
            claim, _ = idem.begin_request(owner, "quiz", Payload(request_id="long"))
            with pytest.raises(HTTPException) as exc:
                await idem.judge_with_lease(owner, claim, grade())
            assert exc.value.status_code == 409
            assert calls == [claim, claim]
            assert stopped.is_set()

    monkeypatch.setattr(idem, "_renew_request", renew)
    asyncio.run(check())
