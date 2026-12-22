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

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url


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
