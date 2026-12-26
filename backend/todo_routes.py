"""待办清单 + 番茄专注 API（挂载到 /api/todos）。

- 待办：列表 / 新建 / 更新 / 软删除（deleted=True）。
- 番茄专注：start 创建 FocusSession，stop 结算 actual_minutes（供成长中心统计）。
后端 app.py 通过 app.include_router(todo_router) 挂载。
"""
from datetime import date, timedelta, timezone
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, StringConstraints, field_validator
from sqlalchemy import func
from sqlalchemy.orm import Session

from .db import get_db
from . import models
from .focus import FOCUS_KINDS
from .timeutil import local_now, utcnow_naive

router = APIRouter(prefix="/api/todos", tags=["todos"])


TodoTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
TodoCategory = Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)]


class _TodoValidation(BaseModel):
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
    title: TodoTitle
    note: str = ""
    category: TodoCategory = ""
    priority: int = Field(default=1, ge=1, le=4)
    due_date: Optional[str] = None  # YYYY-MM-DD


class TodoUpdate(_TodoValidation):
    title: Optional[TodoTitle] = None
    note: Optional[str] = None
    category: Optional[TodoCategory] = None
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
    db.flush()
    result = _todo_out(t)
    db.commit()
    return result


@router.put("/{tid}")
def update_todo(tid: int, p: TodoUpdate, db: Session = Depends(get_db)):
    q = db.query(models.Todo).filter_by(id=tid, deleted=False)
    values = p.model_dump(exclude_none=True)
    if p.due_date is not None:
        values["due_date"] = _parse_date(p.due_date)
    if p.done is not None:
        # 并发重复勾选保留首次完成时间，撤销后再次勾选重新计时。
        values["done_at"] = func.coalesce(models.Todo.done_at, utcnow_naive()) if p.done else None
    if values and not q.update(values, synchronize_session=False):
        raise HTTPException(status_code=404, detail="待办不存在")
    t = q.populate_existing().first()
    if not t:
        raise HTTPException(status_code=404, detail="待办不存在")
    result = _todo_out(t)
    db.commit()
    return result


@router.delete("/{tid}")
def delete_todo(tid: int, db: Session = Depends(get_db)):
    deleted = db.query(models.Todo).filter_by(id=tid, deleted=False).update(
        {"deleted": True}, synchronize_session=False,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="待办不存在")
    db.commit()
    return {"status": "deleted", "id": tid}


@router.post("/{tid}/focus/start")
def focus_start(tid: int, minutes: int = Query(default=25, ge=1, le=1440), db: Session = Depends(get_db)):
    # 在同一个写事务中校验待办，避免软删除恰好插入检查和创建之间。
    active = db.query(models.Todo).filter_by(id=tid, deleted=False).update(
        {"id": models.Todo.id}, synchronize_session=False,
    )
    if not active:
        raise HTTPException(status_code=404, detail="待办不存在")
    fs = models.FocusSession(
        todo_id=tid,
        kind="pomodoro",
        minutes=minutes,
        started_at=utcnow_naive(),
        completed=False,
    )
    db.add(fs)
    db.flush()
    result = {"id": fs.id, "started_at": fs.started_at.replace(tzinfo=timezone.utc).isoformat()}
    db.commit()
    return result


@router.post("/{tid}/focus/stop")
def focus_stop(tid: int, session_id: Annotated[Optional[int], Query(gt=0)] = None,
               db: Session = Depends(get_db)):
    # 放弃的专注记录也会标记 completed=False，但已有结束时间。
    q = db.query(models.FocusSession).filter(
        models.FocusSession.todo_id == tid,
        models.FocusSession.kind.in_(FOCUS_KINDS),
        models.FocusSession.completed.is_(False),
        models.FocusSession.started_at.isnot(None),
        models.FocusSession.ended_at.is_(None),
    )
    if session_id is not None:
        q = q.filter(models.FocusSession.id == session_id)
    fs = q.order_by(models.FocusSession.id.desc()).first()
    if not fs:
        raise HTTPException(status_code=404, detail="无进行中的专注会话")
    if fs.kind == "pomodoro":
        ended_at = utcnow_naive()
        elapsed = ended_at - fs.started_at
    else:
        # 历史 focus 保存本地时间，重复时段按第一次出现解释。跨夏令时须在 UTC 上求差。
        now = local_now()
        started = fs.started_at.replace(tzinfo=now.tzinfo, fold=0)
        elapsed = now.astimezone(timezone.utc) - started.astimezone(timezone.utc)
        ended_at = now.replace(tzinfo=None)
    if elapsed < timedelta(0):
        ended_at, elapsed = fs.started_at, timedelta(0)
    minutes = elapsed // timedelta(minutes=1)
    # 只结算刚选中的会话，竞争失败时不能转而关闭下一条。
    sid = fs.id
    changed = q.filter(models.FocusSession.id == sid).update({
        "ended_at": ended_at, "actual_minutes": minutes, "completed": True,
    }, synchronize_session=False)
    if not changed:
        raise HTTPException(status_code=404, detail="无进行中的专注会话")
    db.commit()
    return {"id": sid, "actual_minutes": minutes}
