"""可选请求幂等：跨 worker 领取，响应与学习状态同事务落库。"""
import asyncio
import hashlib
import json
import uuid
import logging
from datetime import datetime as _real_datetime, datetime, timedelta

from fastapi import HTTPException
from sqlalchemy import Column, DateTime, String, Text
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from .db import Base
from .timeutil import utcnow_naive


def _utcnow():
    if datetime is _real_datetime:
        return utcnow_naive()
    return datetime.utcnow()

LEASE_DURATION = timedelta(minutes=10)
RENEW_INTERVAL_SECONDS = 60


class AnswerRequest(Base):
    __tablename__ = "answer_requests"
    key = Column(String(64), primary_key=True)
    fingerprint = Column(String(64), nullable=False)
    token = Column(String(32), nullable=False)
    lease_until = Column(DateTime, nullable=False)
    response = Column(Text().with_variant(LONGTEXT(), "mysql"))


def _commit_lease(db):
    """提交失败要显式回滚，避免连接回池后仍带有未提交的租约写入。"""
    try:
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise


def begin_request(db, scope, payload):
    request_id = payload.request_id
    if not request_id:
        return None, None
    content = payload.model_dump(exclude={"request_id"})
    fingerprint = hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    key = hashlib.sha256((scope + ":" + request_id).encode()).hexdigest()
    token = uuid.uuid4().hex
    # 领取有独立的提交边界。SQLite 的首条语句若是 SAVEPOINT，释放它就可能
    # 提前提交；唯一冲突只回滚到保存点还会把写锁保留到 HTTP 响应发送结束。
    for _ in range(2):
        now = _utcnow()
        try:
            db.add(AnswerRequest(key=key, fingerprint=fingerprint, token=token,
                                 lease_until=now + LEASE_DURATION))
            _commit_lease(db)
            return (key, token), None
        except IntegrityError:
            row = db.query(
                AnswerRequest.fingerprint, AnswerRequest.token, AnswerRequest.response, AnswerRequest.lease_until,
            ).filter_by(key=key).first()
            db.rollback()  # 只保留值快照，回放大响应或返回冲突时不持有连接。
        if row is not None:
            break
        # 原领取者可能恰好失败并释放了 key，重试一次。
    else:
        raise HTTPException(409, "该次作答状态已变化，请重试")

    if row.fingerprint != fingerprint:
        raise HTTPException(409, "request_id 已用于不同作答")
    if row.response is not None:
        return None, json.loads(row.response)
    now = _utcnow()
    if row.lease_until <= now:
        reclaimed = db.query(AnswerRequest).filter(
            AnswerRequest.key == key, AnswerRequest.token == row.token,
            AnswerRequest.response.is_(None), AnswerRequest.lease_until <= now,
        ).update({"token": token, "lease_until": now + LEASE_DURATION}, synchronize_session=False)
        _commit_lease(db)
        if reclaimed:
            return (key, token), None
    raise HTTPException(409, "该次作答仍在处理中，请稍后重试")


def _renew_request(engine, claim):
    key, token = claim
    with Session(engine) as db:
        changed = db.query(AnswerRequest).filter_by(key=key, token=token, response=None).update(
            {"lease_until": _utcnow() + LEASE_DURATION}, synchronize_session=False,
        )
        _commit_lease(db)
        return bool(changed)


async def judge_with_lease(db, claim, grading):
    """远端判题期间以独立短事务续租；进程退出后，其他 worker 仍可接管。"""
    if claim is None:
        return await grading
    engine = db.get_bind()
    work = asyncio.ensure_future(grading)
    try:
        while not work.done():
            done, _ = await asyncio.wait({work}, timeout=RENEW_INTERVAL_SECONDS)
            if not done:
                try:
                    owned = await asyncio.to_thread(_renew_request, engine, claim)
                except SQLAlchemyError:
                    logging.getLogger(__name__).exception("Unable to renew answer request")
                    continue
                if not owned:
                    raise HTTPException(409, "该次作答已由其他请求接管，请重试获取结果")
        return work.result()
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)


def finish_request(db, claim, response):
    if claim is None:
        return
    key, token = claim
    changed = db.query(AnswerRequest).filter_by(key=key, token=token, response=None).update(
        {"response": json.dumps(response, ensure_ascii=False)}, synchronize_session=False,
    )
    if not changed:
        db.rollback()
        raise HTTPException(409, "该次作答已由其他请求接管，请重试获取结果")


def release_request(db, claim):
    """已知失败先回滚学习状态，再只释放本 worker 未完成的领取。

    提交结果不确定时若成功缓存已存在则保留，不能把已完成请求变成新作答。
    释放本身遇到数据库故障时保留租约恢复，不掩盖原异常。
    """
    try:
        db.rollback()
        if claim is None:
            return
        key, token = claim
        with db.begin():
            db.query(AnswerRequest).filter_by(key=key, token=token, response=None).delete(synchronize_session=False)
    except SQLAlchemyError:
        logging.getLogger(__name__).exception("Unable to release failed answer request")
