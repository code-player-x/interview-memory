"""数据库引擎、会话与声明基类。

- 默认 SQLite（data/interview_memory.db），零运维、clone 即跑；
- 生产可切 PostgreSQL/MySQL：设置环境变量 DATABASE_URL 即可（SQLAlchemy 兼容，表结构无需改动）。

SQLite 需要额外照顾两件事：自定义数据库文件的父目录未必已存在，以及
Web 请求的并发写入会比命令行脚本更容易撞到锁。这里统一处理目录、WAL 和
busy timeout，避免把这些环境差异散落到各个接口里。
"""
import os
import time
from collections import defaultdict
from urllib.parse import unquote

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "interview_memory.db")

def build_database_url(env=None) -> str:
    """解析应用数据库连接串。

    优先级：
    1. 显式非空的 ``DATABASE_URL``（支持 sqlite / postgresql+psycopg2 / mysql+pymysql）；
    2. 结构化 PostgreSQL 变量（设置 ``POSTGRES_HOST`` 时），通过 SQLAlchemy ``URL.create()``
       安全构造连接串，自动转义密码中的 ``@``、``%``、``:``、``/``、``#``、``?`` 等字符，
       并拒绝空密码；
    3. 默认本地 SQLite（``data/interview_memory.db``）。
    """
    source = os.environ if env is None else env
    explicit = (source.get("DATABASE_URL") or "").strip()
    if explicit:
        return explicit

    pg_host = (source.get("POSTGRES_HOST") or "").strip()
    if pg_host:
        raw_port = (source.get("POSTGRES_PORT") or "5432").strip()
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ValueError(f"POSTGRES_PORT 必须是整数，当前值：{raw_port!r}") from exc
        password = source.get("POSTGRES_PASSWORD")
        if password is None or password == "":
            raise ValueError("已配置 POSTGRES_HOST，但 POSTGRES_PASSWORD 为空或未设置")
        user = (source.get("POSTGRES_USER") or "interview").strip() or "interview"
        database = (source.get("POSTGRES_DB") or "interview_memory").strip() or "interview_memory"
        driver = (source.get("POSTGRES_DRIVER") or "postgresql+psycopg2").strip() or "postgresql+psycopg2"
        url_obj = URL.create(
            drivername=driver,
            username=user,
            password=password,
            host=pg_host,
            port=port,
            database=database,
        )
        return url_obj.render_as_string(hide_password=False)

    return "sqlite:///" + _DEFAULT_DB_PATH.replace(os.sep, "/")


# SQLite 默认；DATABASE_URL 或 POSTGRES_HOST 存在则优先（支持 postgresql+psycopg2:// / mysql+pymysql://）
DATABASE_URL = build_database_url()


def _sqlite_file_path(database_url: str):
    """返回 SQLite 文件库的绝对路径；内存库/非 SQLite 返回 ``None``。

    SQLAlchemy 接受 ``sqlite:///relative.db``、``sqlite:////absolute.db`` 以及
    ``file:`` URI。不能只靠字符串拼接，否则自定义 URL 会错误地创建默认 data
    目录，或意外影响 ``:memory:`` 测试库。
    """
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        return None
    database = url.database
    if not database or database == ":memory:" or str(url.query.get("mode", "")).lower() == "memory":
        return None

    database = unquote(database)
    if database.startswith("file:"):
        path, _, query = database[5:].partition("?")
        if "mode=memory" in query or path == ":memory:":
            return None
        database = path
    return os.path.abspath(database)


_SQLITE_FILE_PATH = _sqlite_file_path(DATABASE_URL)
if _SQLITE_FILE_PATH:
    # ``exist_ok`` 让多 worker 同时启动也安全；只创建数据库所在的精确父目录。
    os.makedirs(os.path.dirname(_SQLITE_FILE_PATH), exist_ok=True)

_connect_args = {}
if make_url(DATABASE_URL).get_backend_name() == "sqlite":
    # SQLite 单文件 + 允许跨线程访问（FastAPI 依赖在请求线程中解析）。
    _connect_args = {"check_same_thread": False, "timeout": 30}

engine = create_engine(DATABASE_URL, connect_args=_connect_args, future=True, pool_pre_ping=True)


if make_url(DATABASE_URL).get_backend_name() == "sqlite":
    @event.listens_for(engine, "connect")
    def _configure_sqlite_connection(dbapi_connection, _connection_record):
        """为每条 SQLite 连接设置锁等待；文件库额外启用 WAL。"""
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA busy_timeout=30000")
            # ``:memory:`` 不支持/不需要 WAL，避免测试库行为被意外改变。
            if _SQLITE_FILE_PATH:
                mode = cursor.execute("PRAGMA journal_mode").fetchone()
                if not mode or str(mode[0]).lower() != "wal":
                    for attempt in range(5):
                        try:
                            cursor.execute("PRAGMA journal_mode=WAL")
                            break
                        except Exception as exc:
                            if "locked" not in str(exc).lower() or attempt == 4:
                                raise
                            time.sleep(0.05 * (attempt + 1))
        finally:
            cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()


def _column_names(table_name: str) -> set[str]:
    """从当前 engine 实际连接的数据库读取列名，而非猜测默认 SQLite 路径。"""
    inspector = inspect(engine)
    if not inspector.has_table(table_name):
        return set()
    return {column["name"] for column in inspector.get_columns(table_name)}


def _ensure_column(table, column, definition):
    """兼容旧库；并发建列失败时通过独立连接确认列已存在。"""
    if column in _column_names(table):
        return
    try:
        with engine.begin() as connection:
            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {definition}"))
    except SQLAlchemyError:
        if column not in _column_names(table):
            raise


def _is_partial_or_expression_index(index: dict) -> bool:
    """排除条件索引（partial index）或表达式索引，仅接受覆盖全表 question_id 的唯一索引。"""
    if index.get("expressions"):
        return True
    options = index.get("dialect_options") or {}
    return any(value is not None for key, value in options.items() if key.endswith("_where"))


def _has_unique_question_index(table_name: str, bind=None) -> bool:
    """当前数据库（或当前事务连接）是否已有覆盖全表 ``question_id`` 的单列唯一约束或索引。"""
    inspector = inspect(bind if bind is not None else engine)
    for constraint in inspector.get_unique_constraints(table_name):
        if constraint.get("column_names") == ["question_id"]:
            return True
    for index in inspector.get_indexes(table_name):
        if (
            index.get("unique")
            and index.get("column_names") == ["question_id"]
            and not _is_partial_or_expression_index(index)
        ):
            return True
    return False


def _as_count(value, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _dedupe_wrong_book(connection):
    """合并历史并发写入留下的同题错题本行，再建立唯一索引。"""
    rows = connection.execute(text(
        "SELECT id, question_id, first_wrong_at, wrong_count, last_user_answer, "
        "error_reason, mastery, updated_at FROM wrong_book "
        "WHERE question_id IS NOT NULL ORDER BY question_id, id"
    )).mappings().all()
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)

    for question_id, group in groups.items():
        if len(group) < 2:
            continue
        # 保留最早 id，聚合次数/最早错题时间；状态保守地保留为待复习，避免已掌握
        # 的旧行把新近答错覆盖掉。文本取时间最新且非空的一条。
        keep = min(group, key=lambda item: item["id"])
        latest = sorted(
            group,
            key=lambda item: (str(item["updated_at"] or item["first_wrong_at"] or ""), item["id"]),
            reverse=True,
        )
        first_wrong_at = min(
            (item["first_wrong_at"] for item in group if item["first_wrong_at"] is not None),
            default=None,
        )
        last_user_answer = next(
            (item["last_user_answer"] for item in latest if item["last_user_answer"]),
            keep["last_user_answer"],
        )
        error_reason = next(
            (item["error_reason"] for item in latest if item["error_reason"]),
            keep["error_reason"],
        )
        updated_at = next(
            (item["updated_at"] for item in latest if item["updated_at"] is not None),
            keep["updated_at"],
        )
        mastery = (
            "reviewing"
            if any(item["mastery"] != "mastered" for item in group)
            else "mastered"
        )
        connection.execute(text(
            "UPDATE wrong_book SET first_wrong_at=:first_wrong_at, wrong_count=:wrong_count, "
            "last_user_answer=:last_user_answer, error_reason=:error_reason, mastery=:mastery, "
            "updated_at=:updated_at WHERE id=:id"
        ), {
            "id": keep["id"],
            "first_wrong_at": first_wrong_at,
            # NULL 在历史表中表示至少已有一次答错，不能把它当 0 丢失。
            "wrong_count": sum(_as_count(item["wrong_count"], default=1) for item in group),
            "last_user_answer": last_user_answer,
            "error_reason": error_reason,
            "mastery": mastery,
            "updated_at": updated_at,
        })
        for item in group:
            if item["id"] != keep["id"]:
                connection.execute(text("DELETE FROM wrong_book WHERE id=:id"), {"id": item["id"]})


def _dedupe_review_schedule(connection):
    """合并历史并发写入留下的同题复习计划行，再建立唯一索引。"""
    rows = connection.execute(text(
        "SELECT id, question_id, stage, next_review_at, last_reviewed_at, review_count, status "
        "FROM review_schedule WHERE question_id IS NOT NULL ORDER BY question_id, id"
    )).mappings().all()
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)

    for question_id, group in groups.items():
        if len(group) < 2:
            continue
        keep = min(group, key=lambda item: item["id"])
        stages = [_as_count(item["stage"], default=1) or 1 for item in group]
        next_review_at = min(
            (item["next_review_at"] for item in group if item["next_review_at"] is not None),
            default=None,
        )
        last_reviewed_at = max(
            (item["last_reviewed_at"] for item in group if item["last_reviewed_at"] is not None),
            default=None,
        )
        # 任一 pending 就继续保留复习，避免合并时无意取消待复习任务。
        status = "pending" if any(item["status"] != "done" for item in group) else "done"
        connection.execute(text(
            "UPDATE review_schedule SET stage=:stage, next_review_at=:next_review_at, "
            "last_reviewed_at=:last_reviewed_at, review_count=:review_count, status=:status "
            "WHERE id=:id"
        ), {
            "id": keep["id"],
            "stage": min(stages),
            "next_review_at": next_review_at,
            "last_reviewed_at": last_reviewed_at,
            "review_count": max(_as_count(item["review_count"]) for item in group),
            "status": status,
        })
        for item in group:
            if item["id"] != keep["id"]:
                connection.execute(text("DELETE FROM review_schedule WHERE id=:id"), {"id": item["id"]})


def _ensure_question_uniqueness():
    """兼容已有数据库：先合并重复行，再创建跨后端唯一索引。

    ``create_all`` 不会把新模型上的 ``UniqueConstraint`` 回填到已存在的
    SQLite/PostgreSQL/MySQL 表。这里按数据库方言处理事务语义：
    - PostgreSQL 支持事务内 DDL，用保存点隔离并发建索引冲突；
    - SQLite 用 ``CREATE UNIQUE INDEX IF NOT EXISTS``；
    - MySQL 的 ``CREATE INDEX`` 会隐式提交事务并使保存点失效，因此存在历史
      重复行时拒绝自动在线去重（需先备份后离线迁移），避免破坏性删除被半提交。
    """
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    if not {"wrong_book", "review_schedule"}.issubset(tables):
        return

    dialect = engine.dialect.name
    if dialect == "mysql":
        for table_name in ("wrong_book", "review_schedule"):
            if _has_unique_question_index(table_name):
                continue
            with engine.connect() as connection:
                has_dups = connection.execute(text(
                    f"SELECT 1 FROM {table_name} WHERE question_id IS NOT NULL "
                    "GROUP BY question_id HAVING COUNT(*) > 1 LIMIT 1"
                )).first()
            if has_dups:
                raise RuntimeError(
                    f"MySQL 旧表 {table_name} 存在重复 question_id，因 CREATE INDEX 会隐式提交事务，"
                    "已拒绝自动在线去重，请先完整备份后离线清理重复行再重启。"
                )
            index_name = f"uq_{table_name}_question_id"
            ddl = f"CREATE UNIQUE INDEX {index_name} ON {table_name} (question_id)"
            try:
                with engine.begin() as connection:
                    connection.execute(text(ddl))
                    if not _has_unique_question_index(table_name, bind=connection):
                        raise RuntimeError(
                            f"表 {table_name} 未能建立覆盖全部记录的 question_id 唯一索引"
                            f"（可能存在同名非唯一或条件索引 {index_name}），"
                            "请人工检查并清理冲突索引后重试。"
                        )
            except SQLAlchemyError:
                if not _has_unique_question_index(table_name):
                    raise
        return

    with engine.begin() as connection:
        for table_name in ("wrong_book", "review_schedule"):
            if _has_unique_question_index(table_name, bind=connection):
                continue
            # 已有唯一约束即无需再扫描历史数据；只在首次迁移时合并。
            if table_name == "wrong_book":
                _dedupe_wrong_book(connection)
            else:
                _dedupe_review_schedule(connection)
            index_name = f"uq_{table_name}_question_id"
            ddl = f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} ON {table_name} (question_id)"
            try:
                if dialect == "postgresql":
                    with connection.begin_nested():
                        connection.execute(text(ddl))
                else:
                    connection.execute(text(ddl))
            except SQLAlchemyError:
                if not _has_unique_question_index(table_name, bind=connection):
                    raise
            if not _has_unique_question_index(table_name, bind=connection):
                raise RuntimeError(
                    f"表 {table_name} 未能建立覆盖全部记录的 question_id 唯一索引"
                    f"（可能存在同名非唯一或条件索引 {index_name}），已回滚本次去重迁移，"
                    "请人工检查并清理冲突索引后重试。"
                )


def _is_consistent_sm2_state(reps: int, interval_days: int) -> bool:
    if reps in (0, 1):
        return interval_days == 1
    if reps == 2:
        return interval_days == 6
    return interval_days >= 6


def _backfill_legacy_sm2_schedule():
    """将 42e43ba 已有 SM-2 字段的旧库一次性回填到显式算法归属列。

    42e43ba 已有 ``ease_factor``/``interval_days`` 但尚无 ``schedule_mode`` 与
    ``sm2_repetitions``。该版本中固定艾宾浩斯从不写入 ``interval_days > 0``，
    而 SM-2 每次反馈都会写入 ``interval_days >= 1``：
    - ``interval_days > 0`` 且与 ``reps = max(stage - 1, 0)`` 一致的待复习记录：
      明确属于 SM-2，保留间隔与 EF 并回填 ``schedule_mode='sm2', sm2_repetitions=reps``；
    - ``interval_days > 0`` 但与 SM-2 间隔规律矛盾的混合切换历史记录（如旧版从固定高阶段
      切到 SM-2 留下的 ``stage=8, interval_days=2``）：保守重置算法专属状态，保留累计复习次数；
    - ``interval_days == 0`` 的未复习新计划（``stage=1, review_count=0, status!='done'``）：
      若全局策略已为 ``sm2`` 则归属为 ``sm2``；
    - 其余 ``interval_days == 0`` 的已推进记录保持 ``ebbinghaus``，避免把固定阶段误认成 SM-2。
    """
    with engine.begin() as connection:
        global_mode = "ebbinghaus"
        if inspect(connection).has_table("settings"):
            global_mode_row = connection.execute(
                text("SELECT schedule_mode FROM settings ORDER BY id LIMIT 1")
            ).first()
            if global_mode_row and global_mode_row[0] is not None:
                global_mode = str(global_mode_row[0]).strip().lower()
        rows = connection.execute(text(
            "SELECT id, stage, review_count, status, ease_factor, interval_days "
            "FROM review_schedule"
        )).mappings().all()
        for row in rows:
            stage = max(1, _as_count(row["stage"], default=1))
            review_count = _as_count(row["review_count"], default=0)
            status = str(row["status"] or "pending")
            interval_days = _as_count(row["interval_days"], default=0)
            if interval_days > 0:
                if status == "done":
                    connection.execute(text(
                        "UPDATE review_schedule "
                        "SET schedule_mode='sm2', sm2_repetitions=0 "
                        "WHERE id=:id"
                    ), {"id": row["id"]})
                    continue
                reps = max(stage - 1, 0)
                if _is_consistent_sm2_state(reps, interval_days):
                    connection.execute(text(
                        "UPDATE review_schedule "
                        "SET schedule_mode='sm2', sm2_repetitions=:reps "
                        "WHERE id=:id"
                    ), {"id": row["id"], "reps": reps})
                else:
                    # 历史混合模式存在歧义：保守重置算法专属状态，保留 review_count/last_reviewed_at。
                    connection.execute(text(
                        "UPDATE review_schedule "
                        "SET schedule_mode='sm2', stage=1, sm2_repetitions=0, "
                        "interval_days=0, ease_factor=2.5 "
                        "WHERE id=:id"
                    ), {"id": row["id"]})
            elif global_mode == "sm2" and status != "done" and stage == 1 and review_count == 0:
                connection.execute(text(
                    "UPDATE review_schedule "
                    "SET schedule_mode='sm2', sm2_repetitions=0 "
                    "WHERE id=:id"
                ), {"id": row["id"]})


def _ensure_settings_singleton():
    """保留历史首行配置，统一使用主键1；已迁移库只读最多两条主键。"""
    with engine.begin() as connection:
        ids = connection.execute(text("SELECT id FROM settings ORDER BY id LIMIT 2")).scalars().all()
        if not ids or ids == [1]:
            return
        if ids[0] != 1:
            connection.execute(text("UPDATE settings SET id=1 WHERE id=:old"), {"old": ids[0]})
        connection.execute(text("DELETE FROM settings WHERE id<>1"))


def _ensure_mysql_answer_response_capacity():
    if engine.dialect.name != "mysql":
        return
    from sqlalchemy.dialects.mysql import LONGTEXT
    columns = inspect(engine).get_columns("answer_requests")
    response = next(column for column in columns if column["name"] == "response")
    if not isinstance(response["type"], LONGTEXT):
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE answer_requests MODIFY COLUMN response LONGTEXT NULL"))


def init_db():
    """创建所有表（幂等）。必须在导入 models 后调用，确保表已注册到 Base.metadata。"""
    from . import models  # noqa: F401  (确保表类已注册到元数据)
    from . import retry_models, scheduler_models, idempotency  # noqa: F401
    # checkfirst 的“检查/创建”不是原子的；多 worker 首次启动可能同时建新表。
    # 仅对明确的已存在错误重试，连接失败/权限/schema 错误继续抛出。
    for attempt in range(len(Base.metadata.tables) + 1):
        try:
            Base.metadata.create_all(bind=engine)
            break
        except SQLAlchemyError as exc:
            original = getattr(exc, "orig", exc)
            code = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
            args = getattr(original, "args", ())
            already_exists = (
                code in {"42P07", "42710"} or (args and args[0] == 1050)
                or (engine.dialect.name == "sqlite" and "already exists" in str(original).lower())
            )
            if not already_exists or attempt == len(Base.metadata.tables):
                raise
    rs_cols_before = _column_names("review_schedule")
    needs_legacy_sm2_backfill = (
        "ease_factor" in rs_cols_before
        and "interval_days" in rs_cols_before
        and "schedule_mode" not in rs_cols_before
    )
    keyword_type = "VARCHAR(4096)" if engine.dialect.name == "mysql" else "TEXT"
    _ensure_column("questions", "keywords", keyword_type + " DEFAULT ''")
    _ensure_column("judgment_retries", "question_text", "TEXT")
    _ensure_column("judgment_retries", "reference_answer", "TEXT")
    _ensure_column("wrong_book", "last_submission_id", "INTEGER")
    _ensure_column("settings", "schedule_mode", "VARCHAR(20) DEFAULT 'ebbinghaus'")
    ease_factor_type = "DOUBLE" if engine.dialect.name == "mysql" else "DOUBLE PRECISION"
    _ensure_column("review_schedule", "ease_factor", ease_factor_type + " DEFAULT 2.5")
    _ensure_column("review_schedule", "interval_days", "INTEGER DEFAULT 0")
    _ensure_column("review_schedule", "schedule_mode", "VARCHAR(20) DEFAULT 'ebbinghaus'")
    _ensure_column("review_schedule", "sm2_repetitions", "INTEGER DEFAULT 0")
    _ensure_column("review_schedule", "version", "INTEGER DEFAULT 0")
    if needs_legacy_sm2_backfill:
        _backfill_legacy_sm2_schedule()
    _ensure_mysql_answer_response_capacity()
    _ensure_question_uniqueness()
    _ensure_settings_singleton()


def get_db():
    """FastAPI 依赖：每个请求一个 Session，请求结束自动关闭。"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
