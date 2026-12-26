"""数据库写锁竞争期间，作答接口必须让事件循环继续处理其他请求。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident

import anyio
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from backend import app, models
from backend.db import Base
from backend.idempotency import AnswerRequest


@pytest.fixture(params=["answer", "quiz"])
def submission_case(tmp_path, request):
    engine = create_engine(
        "sqlite:///" + (tmp_path / "concurrency.db").as_posix(),
        connect_args={"check_same_thread": False, "timeout": 15},
    )
    sessions = sessionmaker(bind=engine, autoflush=False)
    quiz = request.param == "quiz"
    items = [{"question_id": qid, "user_answer": "answer"} for qid in ([1, 2] if quiz else [1])]
    if quiz:
        handler, payload = app.quiz_submit, app.QuizSubmitIn(items=items, request_id="quiz")
    else:
        handler, payload = app.answer, app.AnswerIn(**items[0], request_id="answer")
    try:
        Base.metadata.create_all(engine)
        with sessions.begin() as db:
            for item in items:
                db.add(models.Question(id=item["question_id"], question_text="test"))
        yield engine, sessions, handler, payload, len(items)
    finally:
        engine.dispose()


def test_saving_while_another_writer_holds_lock_yields_to_event_loop(submission_case, monkeypatch):
    engine, sessions, handler, payload, count = submission_case
    locked, saving, loop_ready = Event(), Event(), Event()

    def hold_lock():
        with engine.begin() as connection:
            connection.exec_driver_sql("UPDATE questions SET id=id WHERE id=1")
            locked.set()
            if not saving.wait(timeout=10):
                raise AssertionError("作答请求未进入保存阶段")
            # 事件循环处理回调后立即放锁。超时仅用于防止旧实现永久死锁。
            return loop_ready.wait(timeout=3)

    async def submit(pool):
        loop = asyncio.get_running_loop()
        holder = None

        async def judge(*args):
            nonlocal holder
            # 幂等领取和快照读取已完成，此时再由另一连接占用写锁。
            if holder is None:
                holder = pool.submit(hold_lock)
            assert await asyncio.to_thread(locked.wait, 5)
            return True, "ok", "", "agent"

        def before_write(conn, cursor, statement, parameters, context, executemany):
            if locked.is_set() and not saving.is_set() and (context.isupdate or context.isinsert):
                saving.set()
                loop.call_soon_threadsafe(loop_ready.set)

        monkeypatch.setattr(app, "judge", judge)
        event.listen(engine, "before_cursor_execute", before_write)
        try:
            with sessions() as db:
                await handler(payload, db)
            assert await asyncio.wrap_future(holder), "等待数据库写锁时阻塞了事件循环"
        finally:
            event.remove(engine, "before_cursor_execute", before_write)
            saving.set()
            loop_ready.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        asyncio.run(submit(pool))
    with sessions() as db:
        assert db.query(models.Submission).filter_by(is_correct=True).count() == count


@pytest.mark.parametrize("phase", ["claim", "save"])
def test_cancellation_never_races_session_or_leaves_a_claim(submission_case, monkeypatch, phase):
    engine, sessions, handler, payload, count = submission_case
    graded, resume = Event(), Event()
    concurrent_access = []

    async def judge(*args):
        graded.set()
        return True, "ok", "", "agent"

    monkeypatch.setattr(app, "judge", judge)

    async def cancel_during_write(db):
        loop = asyncio.get_running_loop()
        writing = asyncio.Event()
        writer = None

        def pause_write(conn, cursor, statement, parameters, context, executemany):
            nonlocal writer
            if writer is not None or not (context.isinsert or context.isupdate):
                return
            if graded.is_set() != (phase == "save"):
                return
            writer = get_ident()
            loop.call_soon_threadsafe(writing.set)
            assert resume.wait(timeout=5), "数据库操作阻塞了事件循环，取消信号无法送达"

        def guard(method):
            def checked(*args, **kwargs):
                if writer is not None and not resume.is_set() and get_ident() != writer:
                    concurrent_access.append(method.__name__)
                    raise AssertionError("工作线程尚未退出 SQL，禁止并发操作同一个 Session")
                return method(*args, **kwargs)
            return checked

        for name in ("rollback", "commit", "close", "execute"):
            monkeypatch.setattr(db, name, guard(getattr(db, name)))
        event.listen(engine, "before_cursor_execute", pause_write)
        task = asyncio.create_task(handler(payload, db))
        try:
            try:
                await asyncio.wait_for(writing.wait(), timeout=10)
                task.cancel()
                # 让取消信号传到被等待的任务，再允许数据库线程继续。
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            finally:
                resume.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            event.remove(engine, "before_cursor_execute", pause_write)

    with sessions() as owner:
        asyncio.run(cancel_during_write(owner))
    assert not concurrent_access
    with sessions() as check:
        records = check.query(AnswerRequest).all()
        assert all(row.response is not None for row in records)
        assert check.query(models.Submission).count() == len(records) * count
        if phase == "claim":
            assert not records and not graded.is_set()

    # 落库中断可整体回滚或整体提交，重发相同请求都应只记一次。
    with sessions() as retry:
        result = asyncio.run(handler(payload, retry))
    with sessions() as replay:
        assert asyncio.run(handler(payload, replay)) == result
        assert replay.query(models.Submission).count() == count
        assert replay.query(models.Activity).one().answered == count


def test_failed_save_releases_connection_before_waiting_for_cleanup_worker(monkeypatch):
    """一条失败作答与后续正常作答竞争最后的工作线程和数据库连接。"""
    engine = create_engine(
        "sqlite://", poolclass=QueuePool, pool_size=1, max_overflow=0, pool_timeout=2,
        connect_args={"check_same_thread": False},
    )
    sessions = sessionmaker(bind=engine, autoflush=False)

    async def judge(question, *args):
        if question == "removed":
            with sessions.begin() as db:
                db.query(models.Question).filter_by(id=1).delete()
        return True, "ok", "", "agent"

    async def submit(qid):
        with sessions() as db:
            payload = app.AnswerIn(question_id=qid, user_answer="answer", request_id=str(qid))
            return await app.answer(payload, db)

    async def run():
        loop = asyncio.get_running_loop()
        saving, resume = asyncio.Event(), Event()
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous = limiter.total_tokens

        def pause_first_save(conn, cursor, statement, parameters, context, executemany):
            if context.isupdate and not resume.is_set():
                loop.call_soon_threadsafe(saving.set)
                assert resume.wait(timeout=10)

        event.listen(engine, "after_cursor_execute", pause_first_save)
        limiter.total_tokens = 1
        try:
            failed = asyncio.create_task(submit(1))
            await asyncio.wait_for(saving.wait(), timeout=5)
            valid = asyncio.create_task(submit(2))
            # 确保正常请求先排队，失败请求的异步清理只能排在其后。
            with anyio.fail_after(5):
                while not limiter.statistics().tasks_waiting:
                    await asyncio.sleep(0)
            resume.set()
            with pytest.raises(HTTPException) as exc:
                await failed
            assert exc.value.status_code == 404
            assert (await valid)["is_correct"] is True
        finally:
            resume.set()
            limiter.total_tokens = previous
            event.remove(engine, "after_cursor_execute", pause_first_save)

    monkeypatch.setattr(app, "judge", judge)
    try:
        Base.metadata.create_all(engine)
        with sessions.begin() as db:
            db.add(models.Question(id=1, question_text="removed"))
            db.add(models.Question(id=2, question_text="valid"))
        asyncio.run(run())
        with sessions() as db:
            assert db.query(models.Submission).one().question_id == 2
            assert db.query(AnswerRequest).one().response is not None
    finally:
        engine.dispose()
