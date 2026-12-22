"""测试环境前置：必须在任何 backend.app import 之前准备好 ARTICLES_BOOK_DIR。

原因：ARTICLES_BOOK_DIR 在 backend/app.py 模块级求值，StaticFiles mount 也只发生一次。
如果让 test_api.py 先 import，会把默认路径（真实 lianglianglee 备份）锁定，后续
test_article_rewrite.py 设的临时目录就废了。
"""
import atexit
import os
import re
import sys
import tempfile
import uuid
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker


def _with_pg_search_path(url: str, schema: str) -> str:
    """将 PostgreSQL 连接串的 search_path 隔离到独立 schema。

    不把 public 拼在 search_path 后面：SQLAlchemy 的 has_table() 依赖
    pg_table_is_visible()，若 public 中已存在同名表（例如 CI 先前步骤或开发库），
    携带 public 会导致 Base.metadata.create_all() 复用 public 表而破坏隔离。
    PostgreSQL 会隐式优先搜索 pg_catalog，内置类型与函数不受影响。
    """
    parts = urlsplit(url)
    params = parse_qsl(parts.query, keep_blank_values=True)
    search_opt = f"-csearch_path={schema}"
    merged = False
    new_params = []
    for key, value in params:
        if key == "options":
            cleaned = re.sub(r"(?:^|\s)-c\s*search_path=\S+", "", value).strip()
            value = f"{cleaned} {search_opt}".strip() if cleaned else search_opt
            merged = True
        new_params.append((key, value))
    if not merged:
        new_params.append(("options", search_opt))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(new_params), parts.fragment))


def _prepare_test_database_url(test_dir: str) -> str:
    raw_url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not raw_url:
        return "sqlite:///" + os.path.join(test_dir, "test.db")

    if make_url(raw_url).get_backend_name() != "postgresql":
        return raw_url

    schema = f"im_test_{uuid.uuid4().hex[:12]}"
    bootstrap_engine = create_engine(raw_url, future=True)
    try:
        with bootstrap_engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
    finally:
        bootstrap_engine.dispose()

    def _cleanup_pg_schema():
        try:
            db_mod = sys.modules.get("backend.db")
            if db_mod is not None and getattr(db_mod, "engine", None) is not None:
                db_mod.engine.dispose()
        except Exception:
            pass
        cleanup_engine = create_engine(raw_url, future=True)
        try:
            with cleanup_engine.begin() as conn:
                conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        finally:
            cleanup_engine.dispose()

    atexit.register(_cleanup_pg_schema)
    return _with_pg_search_path(raw_url, schema)


# 测试不可继承开发者的真实数据库、文章目录或远端服务凭据。
# 每次 pytest 运行独立建库/独立 PostgreSQL schema，避免重复运行或并行进程互相污染。
TEST_DIR = tempfile.mkdtemp(prefix="im_tests_")
os.environ["SCHEDULER_ENABLED"] = "0"
os.environ["APP_AUTH_USER"] = os.environ["APP_AUTH_PASSWORD"] = ""
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["DATABASE_URL"] = _prepare_test_database_url(TEST_DIR)
for key in (
    "AGENT_JUDGE_URL", "AGENT_JUDGE_TOKEN", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL",
    "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL", "SMTP_HOST", "SMTP_USER",
    "SMTP_PASSWORD", "SMTP_PASS",
):
    os.environ[key] = ""
os.environ["STORAGE_BACKEND"] = "local"

# 临时目录：装一些「lianglianglee 风格 .md 实际是 HTML」用于嗅探测试
FAKE_BOOK = tempfile.mkdtemp(prefix="im_book_")
os.makedirs(os.path.join(FAKE_BOOK, "MySQL"), exist_ok=True)
with open(
    os.path.join(FAKE_BOOK, "MySQL", "04 索引.md"),
    "w",
    encoding="utf-8",
) as f:
    f.write(
        "<!DOCTYPE html>\n"
        '<html><head><link rel="stylesheet" href="/static/index.css"></head>\n'
        '<body><a href="/">根</a><a href="/专栏/MySQL/00 开篇.md">开篇</a></body></html>\n'
    )
# 真·纯文本 .md（不是 HTML）—— 验证不会被误判
with open(os.path.join(FAKE_BOOK, "README.md"), "w", encoding="utf-8") as f:
    f.write("# 这是普通 markdown\n\n文本段落。\n")

os.environ["ARTICLES_BOOK_DIR"] = FAKE_BOOK


@pytest.fixture
def cross_backend_db(tmp_path):
    """统一的跨后端隔离数据库 fixture。

    - 若设置了 PostgreSQL 的 ``TEST_DATABASE_URL``，为当前用例创建独立 schema，并在真实
      Session 上断言方言为 ``postgresql``，用例结束后 ``DROP SCHEMA CASCADE``；
    - 否则使用独立的临时 SQLite 文件库。
    """
    import backend.db as db_mod

    test_db_url = os.environ.get("TEST_DATABASE_URL", "").strip()
    expect_pg = bool(test_db_url and make_url(test_db_url).get_backend_name() == "postgresql")
    if expect_pg:
        assert db_mod.engine.dialect.name == "postgresql", (
            f"Expected PostgreSQL dialect when TEST_DATABASE_URL is PostgreSQL, got {db_mod.engine.dialect.name}"
        )

    pg_schema = None
    if db_mod.engine.dialect.name == "postgresql":
        pg_schema = f"im_iso_{uuid.uuid4().hex[:12]}"
        with db_mod.engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{pg_schema}"'))
        base_url = test_db_url or db_mod.DATABASE_URL
        engine = create_engine(_with_pg_search_path(base_url, pg_schema), future=True, pool_pre_ping=True)
        expected_dialect = "postgresql"
    else:
        engine = create_engine(
            "sqlite:///" + (tmp_path / "isolated.db").as_posix(),
            connect_args={"check_same_thread": False},
            future=True,
        )
        expected_dialect = "sqlite"

    from backend import models, retry_models, scheduler_models, idempotency  # noqa: F401
    db_mod.Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    with sessions() as probe:
        assert probe.get_bind().dialect.name == expected_dialect
    try:
        yield engine, sessions
    finally:
        engine.dispose()
        if pg_schema is not None:
            with db_mod.engine.begin() as conn:
                conn.execute(text(f'DROP SCHEMA IF EXISTS "{pg_schema}" CASCADE'))
