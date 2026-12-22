"""待办清单 + 番茄专注 API（挂载到 /api/todos）。

- 待办：列表 / 新建 / 更新 / 软删除（deleted=True）。
- 番茄专注：start 创建 FocusSession，stop 结算 actual_minutes（供成长中心统计）。
后端 app.py 通过 app.include_router(todo_router) 挂载。
"""
from datetime import datetime, date, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func
from sqlalchemy.orm import Session

from .db import get_db
from . import models
from .timeutil import utcnow_naive

router = APIRouter(prefix="/api/todos", tags=["todos"])


class _TodoValidation(BaseModel):
    @field_validator("title", check_fields=False)
    @classmethod
    def validate_title(cls, value):
        if value is None:
            return value
        value = value.strip()
        if not value:
            raise ValueError("待办标题不能为空")
        return value

    @field_validator("due_date", check_fields=False)
    @classmethod
    def validate_due_date(cls, value):
        if value in (None, ""):
            return value
        # date.fromisoformat validates calendar dates; enforce the API format.
        if len(value) != 10 or date.fromisoformat(value).isoformat() != value:
            raise ValueError("日期必须为有效的 YYYY-MM-DD")
        return value


class TodoIn(_TodoValidation):
    title: str
    note: str = ""
    category: str = ""
    priority: int = Field(default=1, ge=1, le=4)
    due_date: Optional[str] = None  # YYYY-MM-DD


class TodoUpdate(_TodoValidation):
    title: Optional[str] = None
    note: Optional[str] = None
    category: Optional[str] = None
    priority: Optional[int] = Field(default=None, ge=1, le=4)
    due_date: Optional[str] = None
    done: Optional[bool] = None


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    return date.fromisoformat(s)


def _todo_out(t: models.Todo) -> dict:
    return {
        "id": t.id,
        "title": t.title,
        "note": t.note or "",
        "category": t.category or "",
        "priority": t.priority,
        "due_date": t.due_date.isoformat() if t.due_date else "",
        "done": bool(t.done),
        "done_at": t.done_at.isoformat() if t.done_at else "",
        "created_at": t.created_at.isoformat() if t.created_at else "",
        "order_no": t.order_no,
        "deleted": bool(t.deleted),
    }


@router.get("")
def list_todos(
    done: Optional[bool] = None,
    category: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """列出未删除待办；category 为精确分类筛选（空值不筛选）。"""
    q = db.query(models.Todo).filter(models.Todo.deleted == False)
    if done is not None:
        q = q.filter(models.Todo.done == done)
    if category is not None and category.strip():
        q = q.filter(models.Todo.category == category.strip())
    rows = q.order_by(models.Todo.order_no, models.Todo.id).all()
    return [_todo_out(t) for t in rows]


@router.post("")
def create_todo(p: TodoIn, db: Session = Depends(get_db)):
    max_no = db.query(func.max(models.Todo.order_no)).scalar()
    order_no = (max_no + 1) if max_no is not None else 0
    t = models.Todo(
        title=p.title,
        note=p.note,
        category=p.category,
        priority=p.priority,
        due_date=_parse_date(p.due_date),
        done=False,
        order_no=order_no,
        created_at=utcnow_naive(),
        deleted=False,
    )
    db.add(t)
    db.commit()
    db.refresh(t)
    return _todo_out(t)


@router.put("/{tid}")
def update_todo(tid: int, p: TodoUpdate, db: Session = Depends(get_db)):
    t = db.query(models.Todo).filter(models.Todo.id == tid, models.Todo.deleted == False).first()
    if not t:
        raise HTTPException(status_code=404, detail="待办不存在")
    if p.title is not None:
        t.title = p.title
    if p.note is not None:
        t.note = p.note
    if p.category is not None:
        t.category = p.category
    if p.priority is not None:
        t.priority = p.priority
    if p.due_date is not None:
        t.due_date = _parse_date(p.due_date)
    if p.done is not None:
        t.done = p.done
        t.done_at = utcnow_naive() if p.done else None
    db.commit()
    db.refresh(t)
    return _todo_out(t)


@router.delete("/{tid}")
def delete_todo(tid: int, db: Session = Depends(get_db)):
    t = db.query(models.Todo).filter(models.Todo.id == tid, models.Todo.deleted == False).first()
    if not t:
        raise HTTPException(status_code=404, detail="待办不存在")
    t.deleted = True
    db.commit()
    return {"status": "deleted", "id": tid}


@router.post("/{tid}/focus/start")
def focus_start(tid: int, minutes: int = Query(default=25, ge=1, le=1440), db: Session = Depends(get_db)):
    t = db.query(models.Todo).filter(models.Todo.id == tid, models.Todo.deleted == False).first()
    if not t:
        raise HTTPException(status_code=404, detail="待办不存在")
    fs = models.FocusSession(
        todo_id=tid,
        kind="pomodoro",
        minutes=minutes,
        started_at=datetime.now(timezone.utc).replace(tzinfo=None),
        completed=False,
    )
    db.add(fs)
    db.commit()
    db.refresh(fs)
    return {"id": fs.id, "started_at": fs.started_at.replace(tzinfo=timezone.utc).isoformat()}


@router.post("/{tid}/focus/stop")
def focus_stop(tid: int, session_id: int = None, db: Session = Depends(get_db)):
    q = db.query(models.FocusSession).filter(
        models.FocusSession.todo_id == tid, models.FocusSession.completed == False
    )
    if session_id:
        q = q.filter(models.FocusSession.id == session_id)
    fs = q.order_by(models.FocusSession.id.desc()).first()
    if not fs:
        raise HTTPException(status_code=404, detail="无进行中的专注会话")
    fs.ended_at = (datetime.now(timezone.utc).replace(tzinfo=None)
                   if fs.kind == "pomodoro" else datetime.now())
    fs.actual_minutes = (
        int((fs.ended_at - fs.started_at).total_seconds() // 60) if fs.started_at else 0
    )
    fs.completed = True
    db.commit()
    return {"id": fs.id, "actual_minutes": fs.actual_minutes}
