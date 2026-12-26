"""历史统计修复与正常作答同时进行时，不能把已提交的新计数覆盖成旧快照。"""
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend import learning, models
from backend.db import Base


@pytest.fixture
def sessions(tmp_path):
    engine = create_engine("sqlite:///" + (tmp_path / "activity.db").as_posix())
    try:
        Base.metadata.create_all(engine, tables=[models.Activity.__table__, models.Submission.__table__])
        yield sessionmaker(bind=engine, autoflush=False)
    finally:
        engine.dispose()


def _answer(db, at):
    row = models.Submission(question_id=1, submitted_at=at, is_correct=True)
    db.add(row)
    db.flush()
    learning.record_submission_activity(db, True, at.date(), submission=row, tz=timezone.utc)


@pytest.mark.parametrize("single_day", [True, False], ids=["one-day", "all-days"])
@pytest.mark.parametrize("when", ["between_reads", "before_update", "before_insert"])
def test_repair_preserves_new_activity_and_only_counts_own_writes(sessions, single_day, when):
    at = datetime(2026, 6, 1, 12)
    day = at.date()
    tomorrow = at + timedelta(days=1)
    with sessions.begin() as seed:
        seed.add(models.Submission(question_id=1, submitted_at=at, is_correct=True))
        if when != "before_insert":
            value = 1 if when == "between_reads" else 0
            seed.add(models.Activity(day=day, answered=value, correct=value, wrong=0))
        if not single_day:
            # 同批另一日存在真实的缺计，仍应成功修复。
            seed.add(models.Submission(question_id=1, submitted_at=tomorrow, is_correct=False))
            seed.add(models.Activity(day=tomorrow.date(), answered=0, correct=0, wrong=0))

    injected = False
    read_tables = set()

    def write_from_other_connection(conn, cursor, statement, params, context, executemany):
        nonlocal injected
        if injected:
            return
        sql = " ".join(statement.lower().split())
        if when == "between_reads":
            # 不依赖先读哪个表。在读取第二张表之前，用另一个连接提交一次新作答。
            read_tables.update(table for table in ("activity", "submissions") if f"from {table}" in sql)
            if len(read_tables) < 2:
                return
        # 两种待修复状态都在首次写操作前触发。批量 flush 可能先更新另一日再插入缺行。
        elif not (context.isupdate or context.isinsert):
            return
        injected = True
        with sessions.begin() as writer:
            if when == "before_update":
                # 另一个维护任务已先补齐旧日，接着有一条正常作答。
                writer.query(models.Activity).filter_by(day=day).update({"answered": 1, "correct": 1})
            _answer(writer, at + timedelta(minutes=1))

    with sessions.begin() as audit:
        event.listen(audit.connection(), "before_cursor_execute", write_from_other_connection)
        report = learning.reconcile_activity(audit, day if single_day else None, tz=timezone.utc, apply=True)

    assert injected
    with sessions() as check:
        current = check.get(models.Activity, day)
        assert (current.answered, current.correct, current.wrong) == (2, 2, 0)
        if not single_day:
            other = check.get(models.Activity, tomorrow.date())
            assert (other.answered, other.correct, other.wrong) == (1, 0, 1)
    assert report["repaired"] == (0 if single_day else 1)
