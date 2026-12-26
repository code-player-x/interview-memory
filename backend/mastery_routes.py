"""斩题（已掌握移出练习池 / 撤销 / 已斩回收站批量复活）接口。"""
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import models
from .db import get_db
from .timeutil import utcnow_naive

router = APIRouter()


class RestoreMasteredIn(BaseModel):
    category: str = ""
    older_than_days: int = Field(default=0, ge=0, le=3650)


def _utc_iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.isoformat() + "Z"
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _mastered_count(db: Session) -> int:
    return int(
        db.query(func.count(models.QuestionMastery.id))
        .join(models.Question, models.Question.id == models.QuestionMastery.question_id)
        .scalar()
        or 0
    )


@router.get("/api/mastered", summary="已斩题列表")
def list_mastered(
    category: str = "",
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    q = db.query(models.QuestionMastery, models.Question).join(
        models.Question, models.Question.id == models.QuestionMastery.question_id
    )
    if category.strip():
        q = q.filter(func.coalesce(models.Question.category, "") == category.strip())
    total = int(q.count())
    all_ids = [
        int(row[0])
        for row in q.with_entities(models.Question.id)
        .order_by(models.QuestionMastery.mastered_at.desc(), models.Question.id.desc())
        .all()
    ]
    rows = (
        q.order_by(models.QuestionMastery.mastered_at.desc(), models.Question.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    items = [
        {
            "id": question.id,
            "category": question.category or "",
            "difficulty": question.difficulty or 3,
            "question_text": question.question_text,
            "mastered_at": _utc_iso(m.mastered_at),
        }
        for m, question in rows
    ]
    return {"total": total, "ids": all_ids, "items": items}


@router.post("/api/mastered/restore", summary="批量复活已斩题目")
def restore_mastered_batch(payload: RestoreMasteredIn, db: Session = Depends(get_db)):
    q = db.query(models.QuestionMastery.id)
    cat = (payload.category or "").strip()
    if cat:
        sub = (
            db.query(models.Question.id)
            .filter(func.coalesce(models.Question.category, "") == cat)
        )
        q = q.filter(models.QuestionMastery.question_id.in_(sub))
    if payload.older_than_days > 0:
        cutoff = utcnow_naive() - timedelta(days=int(payload.older_than_days))
        q = q.filter(models.QuestionMastery.mastered_at <= cutoff)
    target_ids = [row[0] for row in q.all()]
    restored = 0
    if target_ids:
        restored = int(
            db.query(models.QuestionMastery)
            .filter(models.QuestionMastery.id.in_(target_ids))
            .delete(synchronize_session=False)
            or 0
        )
        db.commit()
    return {
        "ok": True,
        "restored": restored,
        "mastered_count": _mastered_count(db),
    }


@router.post("/api/mastered/{question_id}", summary="斩题（标记已掌握并移出练习池）")
def mark_mastered(question_id: int, db: Session = Depends(get_db)):
    exists = db.query(models.Question.id).filter(models.Question.id == question_id).first()
    if not exists:
        raise HTTPException(status_code=404, detail="题目不存在")
    row = (
        db.query(models.QuestionMastery)
        .filter(models.QuestionMastery.question_id == question_id)
        .first()
    )
    now = utcnow_naive()
    if row is None:
        row = models.QuestionMastery(question_id=question_id, mastered_at=now)
        db.add(row)
        try:
            db.commit()
            db.refresh(row)
        except IntegrityError:
            db.rollback()
            row = (
                db.query(models.QuestionMastery)
                .filter(models.QuestionMastery.question_id == question_id)
                .first()
            )
    return {
        "ok": True,
        "question_id": question_id,
        "mastered": True,
        "mastered_at": _utc_iso(row.mastered_at if row else now),
        "mastered_count": _mastered_count(db),
    }


@router.delete("/api/mastered/{question_id}", summary="撤销斩题（恢复到练习池）")
def unmark_mastered(question_id: int, db: Session = Depends(get_db)):
    db.query(models.QuestionMastery).filter(
        models.QuestionMastery.question_id == question_id
    ).delete(synchronize_session=False)
    db.commit()
    return {
        "ok": True,
        "question_id": question_id,
        "mastered": False,
        "mastered_count": _mastered_count(db),
    }
