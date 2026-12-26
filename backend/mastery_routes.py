"""斩题（已掌握移出练习池 / 撤销 / 已斩回收站批量复活）接口。"""
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import models
from .db import get_db
from .timeutil import utcnow_naive

router = APIRouter()

_CATEGORY = func.coalesce(func.nullif(models.Question.category, ""), "未分类")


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
    q = db.query(
        models.Question.id, models.Question.category, models.Question.difficulty,
        models.Question.question_text, models.QuestionMastery.mastered_at,
    ).select_from(models.QuestionMastery).join(
        models.Question, models.Question.id == models.QuestionMastery.question_id
    ).order_by(models.QuestionMastery.mastered_at.desc(), models.Question.id.desc())
    if category.strip():
        q = q.filter(_CATEGORY == category.strip())
    # 客户端需要全部 ID 来跳过已掌握记录，只取当前页的展示字段。
    all_ids = [qid for (qid,) in q.with_entities(models.Question.id)]
    page_ids = all_ids[offset:offset + limit]
    rows = q.filter(models.Question.id.in_(page_ids)).all() if page_ids else []
    items = [
        {
            "id": question.id,
            "category": question.category or "",
            "difficulty": question.difficulty or 3,
            "question_text": question.question_text,
            "mastered_at": _utc_iso(question.mastered_at),
        }
        for question in rows
    ]
    return {"total": len(all_ids), "ids": all_ids, "items": items}


@router.post("/api/mastered/restore", summary="批量复活已斩题目")
def restore_mastered_batch(payload: RestoreMasteredIn, db: Session = Depends(get_db)):
    q = db.query(models.QuestionMastery)
    cat = (payload.category or "").strip()
    if cat:
        sub = (
            db.query(models.Question.id)
            .filter(_CATEGORY == cat)
        )
        q = q.filter(models.QuestionMastery.question_id.in_(sub))
    if payload.older_than_days > 0:
        cutoff = utcnow_naive() - timedelta(days=int(payload.older_than_days))
        q = q.filter(models.QuestionMastery.mastered_at <= cutoff)
    # 过滤和删除在同一条语句中完成，避免生成超长的 ID 参数列表。
    restored = q.delete(synchronize_session=False)
    db.commit()
    return {
        "ok": True,
        "restored": restored,
        "mastered_count": _mastered_count(db),
    }


@router.post("/api/mastered/{question_id}", summary="斩题（标记已掌握并移出练习池）")
def mark_mastered(question_id: int, db: Session = Depends(get_db)):
    # 与删题、题库替换共用题目行写锁，避免检查后旧题被删除而留下孤立记录。
    if not db.query(models.Question).filter_by(id=question_id).update(
            {"id": models.Question.id}, synchronize_session=False):
        raise HTTPException(status_code=404, detail="题目不存在")
    row = (
        db.query(models.QuestionMastery)
        .filter(models.QuestionMastery.question_id == question_id)
        .first()
    )
    if row is None:
        row = models.QuestionMastery(question_id=question_id, mastered_at=utcnow_naive())
        db.add(row)
        db.flush()
    mastered_at = _utc_iso(row.mastered_at)
    db.commit()
    return {
        "ok": True,
        "question_id": question_id,
        "mastered": True,
        "mastered_at": mastered_at,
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
