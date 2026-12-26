"""Mobile discovery, authentication and cross-device study progress sync routes."""
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import case, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import models
from .db import BASE_DIR, get_db
from .learning import count_due_reviews
from .timeutil import local_now, utcnow_naive
from .web_boundary import (
    auth_is_configured,
    issue_mobile_token,
    verify_app_credentials,
)

SERVICE_NAME = "interview-memory"
SERVICE_VERSION = "1.1.0"
MAX_PROGRESS_PAYLOAD_BYTES = 65536
_SCOPE_KEY_RE = re.compile(r"^[a-z0-9_-]{1,64}\Z")

router = APIRouter()


class MobileLoginIn(BaseModel):
    username: str = ""
    password: str = ""
    device_name: str = ""


class ProgressPutIn(BaseModel):
    payload: dict[str, Any]
    device_name: str = ""
    client_updated_at: Optional[str] = None


def _utc_iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.isoformat() + "Z"
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _articles_available() -> bool:
    articles_dir = os.getenv(
        "ARTICLES_BOOK_DIR", os.path.join(BASE_DIR, "articles_book")
    ).strip()
    return bool(articles_dir and os.path.isdir(articles_dir))


def _validate_scope_key(scope_key: str) -> str:
    if not _SCOPE_KEY_RE.match(scope_key):
        raise HTTPException(
            status_code=422,
            detail="scope_key 仅支持 1-64 位小写字母、数字、下划线或连字符",
        )
    return scope_key


def _encode_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _parse_payload(raw: Optional[str]) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        # json.loads accepts non-finite numbers and unpaired surrogates. One
        # legacy row must not prevent the response for all the other scopes.
        _encode_payload(data)
    except (TypeError, ValueError, RecursionError):
        return {}
    return data


def _serialize_progress_row(row: models.StudyProgress) -> dict[str, Any]:
    return {
        "scope_key": row.scope_key,
        "payload": _parse_payload(row.payload_json),
        "device_name": row.device_name or "",
        "version": int(row.version or 1),
        "updated_at": _utc_iso(row.updated_at),
    }


@router.get("/api/mobile/ping", summary="移动端连通性探测")
def mobile_ping():
    return {
        "ok": True,
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "auth_required": auth_is_configured(),
        "server_time": _utc_iso(utcnow_naive()),
    }


@router.post("/api/mobile/login", summary="移动端登录换取 Bearer Token")
def mobile_login(payload: MobileLoginIn):
    if not auth_is_configured():
        return {
            "ok": True,
            "auth_required": False,
            "token": "",
            "expires_at": None,
        }
    if not verify_app_credentials(payload.username, payload.password):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token, expires_at = issue_mobile_token(payload.username)
    return {
        "ok": True,
        "auth_required": True,
        "token": token,
        "expires_at": expires_at,
    }


@router.get("/api/mobile/health", summary="移动端服务健康检查与数据概览")
def mobile_health(db: Session = Depends(get_db)):
    now = utcnow_naive()
    return {
        "ok": True,
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "auth_required": auth_is_configured(),
        "server_time": _utc_iso(now),
        "db_backend": db.get_bind().dialect.name,
        "articles_available": _articles_available(),
        "counts": {
            "questions": int(db.query(func.count(models.Question.id)).scalar() or 0),
            "wrong_book": int(db.query(func.count(models.WrongBook.id)).scalar() or 0),
            "review_due": count_due_reviews(db, now),
            "submissions": int(db.query(func.count(models.Submission.id)).scalar() or 0),
            "notes": int(db.query(func.count(models.QuestionNote.id)).scalar() or 0),
            "mastered": int(
                db.query(func.count(models.QuestionMastery.id))
                .join(models.Question, models.Question.id == models.QuestionMastery.question_id)
                .scalar()
                or 0
            ),
            "todos_open": int(
                db.query(func.count(models.Todo.id))
                .filter(models.Todo.deleted == False, models.Todo.done == False)
                .scalar()
                or 0
            ),
        },
    }


@router.get("/api/sync/progress", summary="拉取跨设备学习进度与今日摘要")
def get_sync_progress(db: Session = Depends(get_db)):
    now = utcnow_naive()
    rows = (
        db.query(models.StudyProgress)
        .order_by(models.StudyProgress.scope_key.asc())
        .all()
    )
    scopes = {}
    for row in rows:
        scopes[row.scope_key] = {
            "payload": _parse_payload(row.payload_json),
            "device_name": row.device_name or "",
            "version": int(row.version or 1),
            "updated_at": _utc_iso(row.updated_at),
        }
    today_activity = (
        db.query(models.Activity.answered)
        .filter(models.Activity.day == local_now().date())
        .first()
    )
    answered_today = int(today_activity[0] or 0) if today_activity else 0
    return {
        "scopes": scopes,
        "server_time": _utc_iso(now),
        "summary": {
            "questions": int(db.query(func.count(models.Question.id)).scalar() or 0),
            "wrong_book": int(db.query(func.count(models.WrongBook.id)).scalar() or 0),
            "review_due": count_due_reviews(db, now),
            "answered_today": answered_today,
        },
    }


@router.put("/api/sync/progress/{scope_key}", summary="保存或更新指定作用域的学习进度")
def put_sync_progress(
    scope_key: str,
    body: ProgressPutIn,
    request: Request,
    db: Session = Depends(get_db),
):
    _validate_scope_key(scope_key)
    try:
        encoded = _encode_payload(body.payload)
    except (TypeError, ValueError, RecursionError) as exc:
        raise HTTPException(status_code=422, detail="payload 无法序列化为 JSON") from exc
    if len(encoded) > MAX_PROGRESS_PAYLOAD_BYTES:
        raise HTTPException(status_code=413, detail="进度数据过大（上限 64KB）")
    serialized = encoded.decode("utf-8")

    device_name = (body.device_name or request.headers.get("x-device-name", "")).strip()[:100]
    try:
        device_name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HTTPException(status_code=422, detail="设备名称含无效字符") from exc
    now = utcnow_naive()
    update_values = {
        "payload_json": serialized,
        "device_name": device_name,
        "version": func.coalesce(models.StudyProgress.version, 0) + 1,
        # Keep the newer timestamp visible if we waited for a concurrent writer.
        "updated_at": case(
            (models.StudyProgress.updated_at > now, models.StudyProgress.updated_at),
            else_=now,
        ),
    }
    scope_query = db.query(models.StudyProgress).filter(
        models.StudyProgress.scope_key == scope_key
    )
    updated = scope_query.update(update_values, synchronize_session=False)
    if updated:
        row = scope_query.populate_existing().one()
    else:
        try:
            with db.begin_nested():
                row = models.StudyProgress(
                    scope_key=scope_key,
                    payload_json=serialized,
                    device_name=device_name,
                    version=1,
                    updated_at=now,
                )
                db.add(row)
                db.flush()
        except IntegrityError:
            scope_query.update(update_values, synchronize_session=False)
            row = scope_query.populate_existing().one()
    if row.updated_at > now:
        # The row is locked by this transaction. Timestamp the late write in
        # commit order so clients comparing updated_at can see the new version.
        row.updated_at = max(row.updated_at, utcnow_naive())
    result = _serialize_progress_row(row)
    db.commit()
    return result


@router.delete("/api/sync/progress/{scope_key}", summary="删除指定作用域的学习进度")
def delete_sync_progress(scope_key: str, db: Session = Depends(get_db)):
    _validate_scope_key(scope_key)
    db.query(models.StudyProgress).filter(
        models.StudyProgress.scope_key == scope_key
    ).delete(synchronize_session=False)
    db.commit()
    return {"ok": True, "scope_key": scope_key}
