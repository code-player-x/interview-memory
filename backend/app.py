"""FastAPI 入口：接口 + 静态托管 + 启动调度器。

职责边界：
- 仅「判题」依赖 Agent（/api/answer 内调用 judge）；
- 题库导入、热力图、错题本、艾宾浩斯调度、邮件发送均由本软件完成。
"""
import os
import re
import json
import uuid
import sys
from tempfile import NamedTemporaryFile
from contextlib import asynccontextmanager
from pathlib import Path
import random
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException, Query, UploadFile, File, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy.orm import Session
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError

from fpdf import FPDF

from .db import init_db, get_db, Base
from . import article_navigation, models
from .judge import judge
from .scheduler import start_scheduler
from .ebbinghaus import (
    DEFAULT_EASE_FACTOR, VALID_SCHEDULE_MODES, advance_stage, get_steps,
    is_mastered, next_review_after_days, next_review_for_stage,
    normalize_schedule_mode, sm2_next,
)
from .todo_routes import router as todo_router
from .learning import _update_wrong_book, _ensure_review_schedule, record_submission_activity
from .idempotency import begin_request, finish_request, judge_with_lease, release_request
from .focus import completed_focus, local_started_at, FOCUS_KINDS
from .ebbinghaus import MAX_REVIEW_DAYS, MAX_REVIEW_STAGES
from .retry import enqueue_pending
from .retry_models import JudgmentRetry
from .storage import get_storage
from .web_boundary import (
    MAX_IMAGE_BYTES, MAX_IMPORT_BYTES, MOBILE_APP_ORIGINS, WebBoundary, validate_image,
)
from .notes_routes import router as notes_router
from .ops_routes import router as ops_router
from .sync_routes import router as sync_router
from .mastery_routes import router as mastery_router
from .timeutil import utc_to_local, utcnow_naive

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
IMPORT_DIR = Path(os.getenv("QUESTION_IMPORT_DIR") or Path(BASE_DIR) / "data" / "imports")
DEFAULT_APP_BASE_URL = os.getenv("APP_BASE_URL", "http://localhost:8000")


def _csv_env(name: str) -> list[str]:
    """读取逗号分隔环境变量，空值代表不开启对应跨域能力。"""
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


def _bounded_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """读取安全上限；错误环境值回退默认，避免启动时被无效配置打断。"""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(minimum, min(value, maximum))


MAX_QUIZ_ITEMS = _bounded_env_int("MAX_QUIZ_ITEMS", 50, 1, 200)
MAX_CONCURRENT_JUDGES = _bounded_env_int("MAX_CONCURRENT_JUDGES", 8, 1, 32)

@asynccontextmanager
async def lifespan(application):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    init_db()
    enabled = os.getenv("SCHEDULER_ENABLED", "1") != "0"
    scheduler = start_scheduler() if enabled else None
    application.state.scheduler = scheduler
    try:
        yield
    finally:
        if scheduler is not None:
            scheduler.shutdown(wait=True)
        application.state.scheduler = None


app = FastAPI(
    lifespan=lifespan,
    title="面试八股文长期记忆训练系统",
    version="1.1.0",
    description="GitHub 风格热力图 + 错题本 + 艾宾浩斯邮件推送 + 多标签题库筛选 + LLM 判题",
)

_CORS_ALLOW_ORIGINS = _csv_env("CORS_ALLOW_ORIGINS")
_ALLOW_MOBILE_ORIGINS = os.getenv("ALLOW_MOBILE_ORIGINS", "1").strip() != "0"
_EFFECTIVE_ORIGINS = list(dict.fromkeys(
    _CORS_ALLOW_ORIGINS + (list(MOBILE_APP_ORIGINS) if _ALLOW_MOBILE_ORIGINS else [])
))


# ----------------------------- 技术文章摘抄（lianglianglee 静态站 · 单服务融合） -----------------------------
# 硬约束：book/ 目录内容严禁修改。文章站 index.html 全部使用绝对路径（/static、/专栏、/文章、
# /PDF、/恋爱必修课、/极客时间、/），无法挂到子路径（否则 404），也不能改 HTML。
# 解决方案：把文章站挂载在 /articles 子路径，并用中间件把「响应正文里」的绝对路径改写为
# /articles/...。磁盘文件零改动，且不再需要单独启动 Gin。
ARTICLES_BOOK_DIR = os.getenv(
    "ARTICLES_BOOK_DIR", os.path.join(BASE_DIR, "articles_book")
).strip()
ARTICLES_PREFIX = "/articles"
ARTICLES_AVAILABLE = bool(ARTICLES_BOOK_DIR and os.path.isdir(ARTICLES_BOOK_DIR))
ARTICLES_UNAVAILABLE_MESSAGE = "技术文章资源未配置；请设置 ARTICLES_BOOK_DIR 指向 book 目录。"
# 兜底约束正文内可能过宽的元素（img/table/pre/svg/video/canvas），避免撑爆 iframe 视口产生横滚
# max-width:100% + height:auto 让原生超宽的流程图/表格按父容器自适应缩小
# box-sizing:border-box 让 padding 不外溢
_ART_BOOKCONTENT_INLINE_STYLE_RE = re.compile(
    r'(<div class="book-content")\s+style="[^"]*\bmax-width\b[^"]*"',
    re.IGNORECASE,
)
# 文章站实际使用的绝对路径前缀（对 book/ 全量扫描所得；明文 + URL 编码两种都覆盖）
_ART_ABS_PREFIXES = [
    "/static", "/专栏", "/文章", "/PDF", "/恋爱必修课", "/极客时间",
    "/%e4%b8%93%e6%a0%8f", "/%e6%96%87%e7%ab%a8",
    "/%e6%81%8b%e7%88%b1%e5%bf%85%e4%bf%ae%e8%af%be", "/%e6%9e%81%e5%ae%a2%e6%97%b6%e9%97%b4",
]
_ART_ABS_RE = re.compile("|".join(re.escape(p) for p in _ART_ABS_PREFIXES), re.IGNORECASE)
# 根路径链接（href="/"、src="/"、action="/"）→ /articles
_ART_ROOT_ATTR_RE = re.compile(r'(?i)(href|src|action)=("|\')/(\2)')
# lianglianglee 备份站「.md 实为 HTML」嗅探标记：取 body 头部前 512 字节判断
_ART_HTML_SNIFF = (
    b"<!doctype", b"<html", b"<head", b"<body",
)
# iframe 嵌入适配样式：注入到 <head> 末尾，覆盖 lianglianglee 模板硬编码的
# .book-content { max-width: 960px; margin: 0 auto }，让正文铺满可用宽度。
# 关键点（按优先级）：
#   1. 用 `html body .book-content` 提升 specificity，确保稳赢内联 style。
#   2. 同时设 `max-width:none !important` + `width:100% !important`，覆盖内联 `max-width:960px`。
#   3. `.book-content` 的 margin-left 必须为 0：外侧 `.off-canvas-content` 已用
#      margin-left:12rem 给固定侧栏让位，若这里再加 12rem 会变成「双重 margin」，
#      内容被右推并顶出视口 → 父级 overflow-x:auto 切出横向滚动条（历史 bug 根因）。
#   4. `box-sizing:border-box` + padding 两侧对称，避免外溢。
#   5. `.off-canvas-content` 加 overflow-x:hidden 兜底，杜绝内部横向滚动条。
#   6. 窄屏（<=820px）缩小间距；侧栏仍保留，避免 iframe 中的文章导航不可达。
_ART_FULLWIDTH_CSS = (
    "<style data-interview-memory='fullwidth'>"
    # 正文容器：铺满父级（off-canvas-content 已让出侧栏宽度），不再右移
    "html body .book-content{"
    "max-width:none!important;width:100%!important;"
    "margin-left:0!important;margin-right:0!important;"
    "margin-top:0!important;margin-bottom:0!important;"
    "padding-left:0.75rem!important;padding-right:0.75rem!important;"
    "box-sizing:border-box!important;"
    "overflow-x:hidden!important;overflow-y:auto!important;"
    "}"
    # 父级：保留对固定侧栏的 12rem 让位，纵向可滚，横向 hidden 兜底
    "html body .off-canvas-content{margin-left:12rem!important;overflow-y:auto!important;overflow-x:hidden!important;padding-left:1rem!important;padding-right:1rem!important;}"
    # body 自身去掉横向 hidden，确保代码块过长能横滚而不是被静默切掉
    "html body{overflow-x:auto!important;}"
    # 兜底约束正文内可能过宽的元素：流程图/表格/代码块/图片/视频/canvas
    # 让它们自适应缩小到父容器宽度，不撑爆布局（产生 iframe 横滚）
    ".book-content img,.book-content video,.book-content canvas,"
    ".book-content svg,.book-content table,.book-content pre{"
    "max-width:100%!important;height:auto!important;box-sizing:border-box!important;"
    "}"
    ".book-content pre{overflow-x:auto!important;}"
    # 窄屏（<=820px）：缩小正文间距，但不隐藏文章自身的侧栏
    "@media (max-width:820px){"
    "html body .off-canvas-content{margin-left:0!important;padding-left:0.5rem!important;padding-right:0.5rem!important;}"
    "html body .book-content{padding-left:0!important;padding-right:0!important;}"
    "}"
    "</style>"
)


class ArticleRewriteMiddleware(BaseHTTPMiddleware):
    """挂载在 /articles 子路径下的文章站专用中间件。

    两件事：
      1. 路径重写：把响应正文里的绝对路径（/static、/专栏、/文章、href="/" 等）改写为 /articles/...
         —— 因为 book/ 目录里的 HTML 用了根绝对路径，无法直接挂到子路径，必须改响应不改磁盘。
      2. lianglianglee 备份站里的 .md 文件其实是 HTML，但 Starlette StaticFiles 按扩展名返回
         text/plain / text/x-markdown，浏览器会按纯文本把源码显示出来。这里嗅探头部强制
         改为 text/html 并一并执行路径重写，让 iframe 真正渲染文章内容。
    """

    def __init__(self, app):
        super().__init__(app)

    @staticmethod
    def _is_rewritable_text(ctype: str) -> bool:
        c = ctype.lower()
        return (
            "text/html" in c
            or "text/css" in c
            or "javascript" in c
            or "text/plain" in c
            or "text/markdown" in c
            or "text/x-markdown" in c
            or "application/xhtml" in c
        )

    @staticmethod
    def _strip_content_length(headers):
        return {k: v for k, v in headers.items() if k.lower() != "content-length"}

    @staticmethod
    def _strip_content_type(headers):
        """剥掉 content-type：让 media_type 参数接管，避免被原响应带错。"""
        return {k: v for k, v in headers.items() if k.lower() != "content-type"}

    async def dispatch(self, request, call_next):
        if not request.url.path.startswith(ARTICLES_PREFIX):
            return await call_next(request)

        response = await call_next(request)
        ctype = (response.headers.get("content-type", "") or "").lower()
        if not self._is_rewritable_text(ctype):
            return response

        body = b""
        async for chunk in response.body_iterator:
            body += chunk

        # 嗅探：body 头部像 HTML（常见 lianglianglee .md 备份）→ 强制改 text/html
        needs_html = "text/html" not in ctype
        if needs_html:
            head = body[:512].lstrip().lower()
            if any(head.startswith(tag) for tag in _ART_HTML_SNIFF):
                ctype = "text/html; charset=utf-8"
                needs_html = False

        # 真正需要重写的只有 HTML/CSS/JS；其他（真·纯文本、XML 等）原样透传
        if needs_html and "text/css" not in ctype and "javascript" not in ctype:
            headers = self._strip_content_length(response.headers)
            return Response(
                content=body,
                status_code=response.status_code,
                headers=headers,
                media_type=response.headers.get("content-type"),
            )

        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            headers = self._strip_content_length(response.headers)
            return Response(
                content=body,
                status_code=response.status_code,
                headers=headers,
                media_type=response.headers.get("content-type"),
            )

        # 1) 绝对路径前缀 → /articles/前缀
        text = _ART_ABS_RE.sub(lambda m: ARTICLES_PREFIX + m.group(0), text)
        # 2) 根路径属性值 "/" → "/articles/"（补尾斜杠，否则站内根链接点击 404）
        text = _ART_ROOT_ATTR_RE.sub(r"\1=\2" + ARTICLES_PREFIX + "/" + r"\2", text)
        # 3) 删除 .book-content 上的 inline style（CSS !important 压不过 inline，必须删）
        #    仅匹配含 max-width 的情况，不会误伤其他合法 inline style
        text = _ART_BOOKCONTENT_INLINE_STYLE_RE.sub(r"\1", text)
        # 3) iframe 适配：注入 CSS 覆盖 lianglianglee 模板的 max-width:960px。
        #    命中最后一个 </head>（lianglianglee 有嵌套 <head><head> 结构，插在真正的
        #    head 闭合前才干净），兜底没 </head> 就插到 <body> 前。
        if "text/html" in ctype:
            text = article_navigation.restore_navigation(text)
        head_end = text.rfind("</head>")
        if head_end != -1:
            text = text[:head_end] + _ART_FULLWIDTH_CSS + text[head_end:]
        else:
            text = _ART_FULLWIDTH_CSS + text
        new_body = text.encode("utf-8")
        headers = self._strip_content_length(response.headers)
        headers = self._strip_content_type(headers)
        # 浏览器缓存控制：HTML 经常被改写，必须禁用中间缓存避免拿旧版
        headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        headers["Pragma"] = "no-cache"
        headers["Expires"] = "0"
        resp = Response(
            content=new_body,
            status_code=response.status_code,
            headers=headers,
            media_type=ctype,
        )
        return resp


app.add_middleware(ArticleRewriteMiddleware)


app.add_middleware(WebBoundary, origins=_EFFECTIVE_ORIGINS)
if _EFFECTIVE_ORIGINS:
    # 单服务同源访问不需要 CORS。仅对显式配置的前端来源以及 Capacitor 本地 WebView
    # 来源开启，并放在 WebBoundary 外层，确保 401/403 等鉴权响应也能携带 CORS 响应头。
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_EFFECTIVE_ORIGINS,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Device-Name"],
        expose_headers=["X-Review-Total-Due", "X-Export-Count"],
    )
app.include_router(ops_router)
app.include_router(sync_router)
app.include_router(mastery_router)


# ----------------------------- Pydantic 模型 -----------------------------
class QuestionImport(BaseModel):
    platform: str = ""
    category: str = ""
    tags: str = ""  # 逗号分隔的多标签
    question_text: str
    reference_answer: str = ""
    difficulty: int = 1
    keywords: str = ""
    images: str = ""

    @model_validator(mode="before")
    @classmethod
    def legacy_export_defaults(cls, data):
        # 早期导出的 JSON 会保留 SQLite 可空列的 null；重新导入时按字段默认值处理。
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data


class QuestionImportBatch(BaseModel):
    path: Optional[str] = None  # 若为空，使用默认题库路径


class BankQuestion(BaseModel):
    question: str = ""
    platform: str = ""
    category: str = ""
    key_points: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    difficulty: int = 2


class QuestionImportList(BaseModel):
    items: List[QuestionImport]


def _import_questions(items: list[QuestionImport], db: Session) -> dict:
    seen = set()
    imported = 0
    for item in items:
        text = item.question_text.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        if db.query(models.Question.id).filter(models.Question.question_text == text).first():
            continue
        db.add(models.Question(**item.model_dump(exclude={"question_text"}), question_text=text,
                               created_at=utcnow_naive()))
        imported += 1
    db.commit()
    return {"imported": imported, "skipped": len(items) - imported, "total": len(items)}


class AnswerIn(BaseModel):
    question_id: int
    user_answer: str
    request_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


class ReviewFeedback(BaseModel):
    remembered: bool = True
    quality: Optional[int] = Field(default=None, ge=0, le=5)
    expected_stage: Optional[int] = None
    expected_review_count: Optional[int] = None
    expected_status: Optional[str] = None
    expected_version: Optional[int] = None
    expected_schedule_mode: Optional[str] = None


class SettingsIn(BaseModel):
    email: str = ""
    push_time: str = "09:00"
    ebbinghaus_steps: str = "1,2,4,7,15,30,60"
    app_base_url: str = DEFAULT_APP_BASE_URL
    schedule_mode: Optional[str] = None


class QuestionOut(BaseModel):
    id: int
    platform: str
    category: str
    tags: str
    difficulty: int
    question_text: str
    keywords: str = ""  # 重点关键词，逗号分隔（用于前端高亮）
    images: str = ""  # JSON 数组：附件图片 URL（由 reference_answer 内 markdown 推导，亦可显式覆盖）


class QuestionDetailOut(QuestionOut):
    reference_answer: str
    is_mastered: bool = False


class CategoryDetailOut(BaseModel):
    name: str
    count: int
    mastered_count: int = 0
    icon: str
    description: str


class QuestionUpdate(BaseModel):
    platform: Optional[str] = None
    category: Optional[str] = None
    tags: Optional[str] = None
    difficulty: Optional[int] = None
    question_text: Optional[str] = None
    reference_answer: Optional[str] = None
    keywords: Optional[str] = None  # 重点关键词，逗号分隔
    images: Optional[str] = None  # 显式覆盖；为 None 时按 reference_answer 内 ![alt](url) 重新推导


class AnswerOut(BaseModel):
    submission_id: Optional[int] = None
    is_correct: Optional[bool]
    explanation: str
    error_reason: str
    source: str
    reference_answer: str


class QuizSubmitItem(BaseModel):
    question_id: int
    user_answer: str = ""


class QuizSubmitIn(BaseModel):
    items: List[QuizSubmitItem]
    request_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


class QuizResultItem(BaseModel):
    question_id: int
    submission_id: Optional[int] = None
    is_correct: Optional[bool] = None
    explanation: str = ""
    error_reason: str = ""
    judge_by: str = ""
    reference_answer: str = ""
    user_answer: str = ""


class QuizSubmitOut(BaseModel):
    results: List[QuizResultItem]


class InterviewExpIn(BaseModel):
    company: str
    role: str = ""
    position: str = ""
    offer_result: str = ""
    content: str
    questions: str = ""


class InterviewExpOut(BaseModel):
    id: int
    company: str
    role: str
    position: str
    offer_result: str
    content: str
    questions: str
    created_at: str


# ----------------------------- 工具函数 -----------------------------
_DEFAULT_SETTINGS = {
    "email": "",
    "push_time": "09:00",
    "ebbinghaus_steps": "1,2,4,7,15,30,60",
    "app_base_url": DEFAULT_APP_BASE_URL,
    "schedule_mode": "ebbinghaus",
}


def get_settings(db: Session) -> models.Settings:
    s = db.get(models.Settings, 1)
    if not s:
        try:
            with db.begin_nested():
                s = models.Settings(id=1, **_DEFAULT_SETTINGS)
                db.add(s)
                db.flush()
        except IntegrityError:
            s = db.get(models.Settings, 1)

    # 兼容旧库：早期 Settings 列没有数据库默认值，已有行可能留下 NULL。
    # 仅补齐 NULL，不覆盖用户已保存的任何非空配置。
    changed = False
    for field, default in _DEFAULT_SETTINGS.items():
        if getattr(s, field) is None:
            setattr(s, field, default)
            changed = True
    if changed:
        db.flush()
    return s


def _tag_filter(query, tags: str):
    """多标签筛选：逗号分隔、全部精确 token 匹配（AND）。"""
    if not tags:
        return query
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    if not tag_list:
        return query
    for tag in tag_list:
        # ``tags`` 是逗号分隔的 token。不能用 ``%tag%``：它会把 JVM 命中
        # JVM调优，也会把前端分类/题干里的普通词误当标签。
        # 存量数据会忽略标签内的普通空格；查询 token 要按同一规则标准化。
        # LIKE 的转义值只能用于 LIKE，不能拿来与原始 token 做等值比较。
        normalized_tag = tag.replace(" ", "")
        escaped_like = normalized_tag.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        normalized = func.replace(func.coalesce(models.Question.tags, ""), " ", "")
        query = query.filter(
            (normalized == normalized_tag)
            | normalized.like(escaped_like + ",%", escape="\\")
            | normalized.like("%," + escaped_like + ",%", escape="\\")
            | normalized.like("%," + escaped_like, escape="\\")
        )
    return query


_PUSH_TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def _validated_schedule_settings(payload: SettingsIn) -> tuple[str, str, Optional[str]]:
    """验证设置输入，并返回标准化的 (HH:MM, steps, schedule_mode)；失败时绝不改数据库。"""
    push_time = (payload.push_time or "").strip()
    if not _PUSH_TIME_RE.fullmatch(push_time):
        raise HTTPException(status_code=422, detail="push_time 必须是 HH:MM（00:00–23:59）")

    raw_parts = (payload.ebbinghaus_steps or "").split(",")
    parts = [part.strip() for part in raw_parts]
    if not parts or any(not part for part in parts):
        raise HTTPException(status_code=422, detail="ebbinghaus_steps 必须是逗号分隔的正整数")
    try:
        steps = [int(part) for part in parts]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="ebbinghaus_steps 必须是逗号分隔的正整数") from exc
    if (len(steps) > MAX_REVIEW_STAGES or any(step <= 0 or step > MAX_REVIEW_DAYS for step in steps)
            or any(a >= b for a, b in zip(steps, steps[1:]))):
        raise HTTPException(status_code=422, detail=f"复习间隔须严格递增，每个间隔为1至{MAX_REVIEW_DAYS}天，最多{MAX_REVIEW_STAGES}阶段")
    schedule_mode = None
    if payload.schedule_mode is not None:
        normalized_mode = payload.schedule_mode.strip().lower()
        if normalized_mode not in VALID_SCHEDULE_MODES:
            raise HTTPException(status_code=422, detail="schedule_mode 必须是 ebbinghaus 或 sm2")
        schedule_mode = normalized_mode
    return push_time, ",".join(str(step) for step in steps), schedule_mode


def _increment_activity(
    db: Session,
    is_correct: Optional[bool],
    day: Optional[date] = None,
    *,
    submission: Optional[models.Submission] = None,
):
    """原子增加当天热力图计数；若当天 Activity 缺失则先从 submissions 重建完整历史。"""
    record_submission_activity(db, is_correct, day, submission=submission)


def _persist_answer_result(
    db: Session,
    question: models.Question,
    user_answer: str,
    is_correct: Optional[bool],
    explanation: str,
    error_reason: str,
    source: str,
    *,
    judge_input: Optional[tuple[str, Optional[str]]] = None,
):
    """写入一次作答及其所有本地副作用；调用方统一在最后 commit。"""
    if not db.query(models.Question).filter_by(id=question.id).update(
            {"id": models.Question.id}, synchronize_session=False):
        raise HTTPException(404, "题目已删除，无法保存本次作答")
    now = utcnow_naive()
    submission = models.Submission(
        question_id=question.id,
        user_answer=user_answer,
        is_correct=is_correct,
        judge_by=source,
        explanation=explanation,
        submitted_at=now,
    )
    db.add(submission)
    db.flush()
    activity_day = utc_to_local(now).date()
    if source == "pending" and is_correct is None:
        enqueue_pending(db, submission, activity_day=activity_day,
                        judge_input=judge_input or (question.question_text, question.reference_answer))
    _increment_activity(db, is_correct, activity_day, submission=submission)
    if is_correct is False:
        _update_wrong_book(db, question.id, user_answer, error_reason or "", now)
        _ensure_review_schedule(db, question.id, now)
    db.flush()
    return submission.id


# 旧导入有 NULL、空串和「未分类」三种写法，卡片计数与后续筛选使用同一口径。
QUESTION_CATEGORY = func.coalesce(func.nullif(models.Question.category, ""), "未分类")

# 分类 -> emoji 图标映射（面试鸭风格的大分类卡片）
_CATEGORY_ICONS = {
    # 精确匹配优先
    "concurrenthashmap": "🔀",
    "算法手撕": "✍️",
    "工程与并发": "⚙️",
    "记忆与上下文": "🧠",
    "java": "☕", "python": "🐍", "go": "🐹", "golang": "🐹", "c++": "➕", "c#": "♯",
    "javascript": "🟨", "js": "🟨", "typescript": "📘", "ts": "📘",
    "前端": "💻", "frontend": "💻", "vue": "🟩", "react": "⚛️", "angular": "🅰️",
    "mysql": "🐬", "redis": "🔴", "kafka": "📨", "rabbitmq": "🐰", "rocketmq": "🚀",
    "mongodb": "🍃", "mongo": "🍃", "elasticsearch": "🔎", "es": "🔎", "clickhouse": "🏠",
    "spring": "🌱", "springboot": "🥾", "springcloud": "☁️", "spring cloud": "☁️",
    "mybatis": "🟦", "netty": "🕸️", "nginx": "🟩", "tomcat": "🐈", "dubbo": "🦅",
    "git": "🌿", "docker": "🐳", "kubernetes": "☸️", "k8s": "☸️", "linux": "🐧",
    "操作系统": "🖥️", "os": "🖥️", "计算机网络": "🌐", "网络": "🌐", "network": "🌐",
    "算法": "📐", "数据结构": "🌲", "设计模式": "🎨", "手写": "✍️", "手撕": "✍️",
    "jvm": "☕", "并发": "🧵", "多线程": "🧵", "线程": "🧵", "锁": "🔒",
    "分布式": "🌐", "微服务": "🧩", "消息队列": "📨", "mq": "📨",
    "后端": "⚙️", "backend": "⚙️", "服务端": "🖧",
    "场景题": "🎭", "系统设计": "🏗️", "架构": "🏗️", "system design": "🏗️",
    "智力题": "🧩", "puzzle": "🧩", "数学题": "🔢",
    "ai": "🤖", "agent": "🤖", "llm": "🧠", "大模型": "🧠", "rag": "🔍",
    "智能体": "👥", "多智能体": "👥", "提示工程": "💡", "prompt": "💡",
    "推理": "🧠", "模型": "🔧", "微调": "🔧", "向量": "🧬", "检索": "🔍",
    "安全": "🛡️", "对齐": "🛡️", "工具": "🛠️", "调用": "🛠️",
    "运维": "🚀", "devops": "🚀", "sre": "🚀", "测试": "🧪", "qa": "🧪",
    "hr": "💼", "behavioral": "💼", "面经": "📝", "校招": "🎓", "社招": "💼",
    "评估": "📊", "观测": "📊", "监控": "📊", "日志": "📜",
    "记忆": "🧠", "上下文": "💬", "知识": "📚",
    "concurrent": "🧵", "hashmap": "🔀", "map": "🗺️", "hashtable": "🔀", "推理引擎与框架": "⚡", "kv cache 与显存优化": "💾", "分布式训练与集合通信": "🔗", "算子、cuda 与编译优化": "🎛️", "ai 平台与集群调度": "☁️", "ai infra 手撕与编程": "✍️",
}


# 分类 -> 简短描述（面试鸭风格卡片副标题）
_CATEGORY_DESCRIPTIONS = {
    "java": "企业级后端开发核心语言面试题",
    "jvm": "Java 虚拟机、内存模型与 GC 面试题",
    "python": "Python 语言特性与工程实践面试题",
    "go": "Go 语言并发与工程实践面试题",
    "golang": "Go 语言并发与工程实践面试题",
    "mongodb": "文档数据库、BSON 与数据建模面试题",
    "c++": "现代 C++、内存管理、并发与高性能底层开发面试题",
    "mysql": "关系型数据库与 SQL 优化面试题",
    "redis": "高性能缓存与分布式锁面试题",
    "kafka": "高吞吐消息队列面试题",
    "rabbitmq": "RabbitMQ 消息队列面试题",
    "rocketmq": "RocketMQ 消息队列面试题",
    "spring": "Spring 框架核心原理面试题",
    "springboot": "Spring Boot 自动配置与实战面试题",
    "springcloud": "Spring Cloud 微服务面试题",
    "并发编程": "多线程、锁与并发容器面试题",
    "分布式": "分布式系统理论与中间件面试题",
    "操作系统": "进程线程、内存与 IO 面试题",
    "计算机网络": "TCP/IP、HTTP 与网络协议面试题",
    "算法手撕": "常考算法与数据结构手写题",
    "数据结构": "链表、树、哈希表等数据结构面试题",
    "设计模式": "常用设计模式与最佳实践",
    "场景题": "系统设计与业务场景分析题",
    "智力题": "逻辑思维与算法谜题",
    "rag与知识": "检索增强生成与知识库面试题",
    "agent架构": "LLM Agent 设计与实现面试题",
    "多智能体": "Multi-Agent 系统协作面试题",
    "提示工程": "Prompt 设计与优化面试题",
    "模型微调与对齐": "大模型微调、RLHF 与安全对齐",
    "评估与观测": "LLM 评测、监控与可观测性",
    "主流框架": "LangChain / LangGraph 等框架使用",
    "工具调用与function calling": "Function Calling 与工具链",
    "多模态与向量检索": "向量数据库与多模态 RAG",
    "工程与并发": "Go/Java 高并发工程实践",
    "安全与对齐": "AI 安全与价值对齐",
    "推理框架": "vLLM、TensorRT-LLM 等推理优化",
    "记忆与上下文": "长上下文与记忆机制",
    "后端系统设计面试题": "高并发系统设计",
    "后端场景面试题": "业务场景与技术方案",
    "ai 应用架构设计面试题": "LLM 应用、RAG、Agent 架构与算法工程面试题",
    "ai 智能体项目面试题": "AI 智能体项目设计与工程实践面试题",
    "go 基础面试题": "Go 语言基础语法与核心特性面试题",
    "go 标准库面试题": "Go 标准库、并发与底层实现面试题",
    "go 面向对象面试题": "Go 接口、类型系统与面向对象面试题",
    "java 集合面试题": "Java 集合框架与数据结构面试题",
    "java 并发面试题": "Java 多线程、JUC 与并发编程面试题",
    "java 虚拟机面试题": "JVM 内存模型、GC 与调优面试题",
    "spring 面试题": "Spring 框架核心原理与实战面试题",
    "消息队列面试题": "Kafka / RabbitMQ / RocketMQ 消息队列面试题",
    "后端经典面试题合集": "后端经典面试题与算法手撕合集", "推理引擎与框架": "vLLM、SGLang、TensorRT-LLM、批处理调度与量化推理面试题", "kv cache 与显存优化": "PagedAttention、RadixAttention、显存估算与分级缓存优化面试题", "分布式训练与集合通信": "TP/PP/FSDP/ZeRO/EP 并行策略与 NCCL/RDMA 通信排障面试题", "算子、cuda 与编译优化": "CUDA 核函数优化、FlashAttention、Triton、TVM/MLIR 与 Roofline 调优", "ai 平台与集群调度": "高并发推理网关、Cache-Aware 路由、K8s/Slurm GPU 调度与容错", "ai infra 手撕与编程": "PyTorch 核心模块、Attention/量化与 CUDA/Triton 算子手撕代码题",
}


def _category_icon(name: str) -> str:
    """根据分类名返回 emoji 图标，优先精确匹配，其次关键字匹配。"""
    if not name:
        return "📄"
    key = name.lower().strip()
    if key in _CATEGORY_ICONS:
        return _CATEGORY_ICONS[key]
    # 关键字命中：越长越具体的规则优先
    for k, v in sorted(_CATEGORY_ICONS.items(), key=lambda x: -len(x[0])):
        if k in key:
            return v
    return "📄"


def _category_description(name: str) -> str:
    """根据分类名返回简短描述，未命中则返回通用描述。"""
    if not name:
        return "面试题合集"
    key = name.lower().strip()
    if key in _CATEGORY_DESCRIPTIONS:
        return _CATEGORY_DESCRIPTIONS[key]
    for k, v in sorted(_CATEGORY_DESCRIPTIONS.items(), key=lambda x: -len(x[0])):
        if k in key:
            return v
    # 根据关键字兜底
    if any(k in key for k in ("面试题", "题")):
        return "精选面试题"
    return name + " 面试题"


# 参考答案中的图片 markdown 提取：![alt](url)
_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def extract_images(text: str) -> list:
    """从参考答案 markdown 文本中提取所有图片 URL（去重保持顺序）。"""
    if not text:
        return []
    seen, out = set(), []
    for m in _IMG_RE.finditer(text):
        url = m.group(2).strip()
        if url and url not in seen:
            seen.add(url)
            out.append(url)
    return out


def _question_out(question: models.Question, include_reference_answer: bool = False) -> dict:
    """将历史可空题目列规范为前端约定的空字符串。

    早期 SQLite 行允许 platform/category/tags/images/keywords 为 NULL；直接把 ORM
    对象交给 ``QuestionOut`` 会触发 FastAPI 的响应校验 500。读取接口统一在边界
    转换，既不批量改写用户库，也保持前端字段始终为字符串。
    """
    data = {
        "id": question.id,
        "platform": question.platform or "",
        "category": question.category or "",
        "tags": question.tags or "",
        "difficulty": question.difficulty if question.difficulty is not None else 1,
        "question_text": question.question_text or "",
        "keywords": question.keywords or "",
        "images": question.images or "",
    }
    if include_reference_answer:
        data["reference_answer"] = question.reference_answer or ""
    return data


# ----------------------------- 题库导入（Agent -> 软件） -----------------------------
@app.post("/api/questions/import", response_model=QuestionOut, summary="导入单题")
def import_question(payload: QuestionImport, db: Session = Depends(get_db)):
    q = models.Question(**payload.model_dump(), created_at=utcnow_naive())
    db.add(q)
    db.commit()
    db.refresh(q)
    return _question_out(q)


@app.post("/api/questions/import-batch", summary="批量导入题库（JSON）")
def import_question_batch(payload: QuestionImportBatch, db: Session = Depends(get_db)):
    """从 JSON 题库批量导入。path 为空时使用默认 AI 面试题库。"""
    root = IMPORT_DIR.resolve()
    path = (root / (payload.path or "agent_interview_bank.json")).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".json":
        raise HTTPException(400, "请选择导入目录中的 JSON 文件")
    if not path.is_file():
        raise HTTPException(404, "导入文件不存在")
    with path.open("rb") as stream:
        raw = stream.read(MAX_IMPORT_BYTES + 1)
    if len(raw) > MAX_IMPORT_BYTES:
        raise HTTPException(413, "导入文件超过 16 MiB")
    try:
        bank = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, "导入文件不是有效 JSON") from exc
    questions = bank.get("questions") if isinstance(bank, dict) else None
    if not isinstance(questions, list) or not all(isinstance(q, dict) for q in questions):
        raise HTTPException(422, "缺少有效的 questions 数组")
    items = []
    for index, row in enumerate(questions, start=1):
        try:
            item = BankQuestion.model_validate(row)
        except ValidationError as exc:
            raise HTTPException(422, f"第 {index} 条题目字段格式无效") from exc
        tags = sorted({tag.strip() for tag in [item.category, *item.key_points] if tag.strip()})
        items.append(QuestionImport(question_text=item.question, platform=item.platform,
                                    category=item.category, tags=",".join(tags),
                                    reference_answer=item.reference_answer, difficulty=item.difficulty))
    return {**_import_questions(items, db), "path": str(path.relative_to(root))}


@app.get("/api/questions", summary="题库列表")
def list_questions(
    limit: int = 50,
    offset: int = 0,
    keyword: str = "",
    category: str = "",
    difficulty: int = 0,
    level: int = 0,
    tags: str = "",
    order: str = "asc",
    mastery: str = "all",
    db: Session = Depends(get_db),
):
    """题库列表：支持关键词搜索、分类/难度/多标签/斩题状态筛选、分页，返回 {total, items}。

    difficulty: 精确匹配 1~5；level: 1=简单(≤2) 2=中等(=3) 3=困难(≥4)；tags: 逗号分隔多标签。
    mastery: 'all'(默认) | 'unmastered'(未斩) | 'mastered'(已斩) | 'wrong'(仅错题)。
    order: 'asc' (按 id 升序 = 按学习顺序, 默认) 或 'desc' (最新在前).
    """
    q = _filtered_questions(db, keyword, category, difficulty, level, tags)
    mode_m = (mastery or "all").strip().lower()
    if mode_m == "unmastered":
        mastered_sq = db.query(models.QuestionMastery.question_id)
        q = q.filter(~models.Question.id.in_(mastered_sq))
    elif mode_m == "mastered":
        mastered_sq = db.query(models.QuestionMastery.question_id)
        q = q.filter(models.Question.id.in_(mastered_sq))
    elif mode_m == "wrong":
        wrong_sq = db.query(models.WrongBook.question_id)
        q = q.filter(models.Question.id.in_(wrong_sq))
    total = q.count()
    _sort = models.Question.id.asc() if order == "asc" else models.Question.id.desc()
    qs = q.order_by(_sort).offset(offset).limit(limit).all()
    page_ids = [x.id for x in qs]
    mastered_ids = (
        {
            row[0]
            for row in db.query(models.QuestionMastery.question_id)
            .filter(models.QuestionMastery.question_id.in_(page_ids))
            .all()
        }
        if page_ids
        else set()
    )
    return {"total": total, "items": [{
        "id": x.id, "platform": x.platform, "category": x.category,
        "tags": x.tags, "difficulty": x.difficulty, "question_text": x.question_text,
        "keywords": x.keywords or "",
        "reference_answer": x.reference_answer or "",
        "is_mastered": x.id in mastered_ids,
    } for x in qs]}


@app.get("/api/question/{qid}", response_model=QuestionDetailOut, summary="题目详情")
def get_question(qid: int, db: Session = Depends(get_db)):
    """题目详情（含参考答案，供前端「查看解析」）。"""
    q = db.query(models.Question).filter(models.Question.id == qid).first()
    if not q:
        raise HTTPException(status_code=404, detail="题目不存在")
    out = _question_out(q, include_reference_answer=True)
    out["is_mastered"] = bool(
        db.query(models.QuestionMastery.id)
        .filter(models.QuestionMastery.question_id == qid)
        .first()
    )
    return out


# ----------------------------- 图片上传 & 题目更新（答案配图） -----------------------------
@app.post("/api/images/upload", summary="上传图片（用于答案配图）")
def upload_image(file: UploadFile = File(...)):
    content = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "图片超过 8 MiB")
    mime = validate_image(content, file.filename)
    url = get_storage().save(content, file.filename, mime)
    fname = url.rsplit("/", 1)[-1]
    return {"url": url, "filename": fname}


@app.put("/api/questions/{qid}", summary="更新题目（含答案与配图）")
def update_question(qid: int, payload: QuestionUpdate, db: Session = Depends(get_db)):
    """更新题目文本/参考答案；不传 images 时由 reference_answer 内 markdown 自动推导图片列表。"""
    q = db.query(models.Question).filter(models.Question.id == qid).first()
    if not q:
        raise HTTPException(status_code=404, detail="题目不存在")
    if payload.platform is not None:
        q.platform = payload.platform
    if payload.category is not None:
        q.category = payload.category
    if payload.tags is not None:
        q.tags = payload.tags
    if payload.difficulty is not None:
        q.difficulty = payload.difficulty
    if payload.question_text is not None:
        q.question_text = payload.question_text
    if payload.reference_answer is not None:
        q.reference_answer = payload.reference_answer
        # 参考答案文本是唯一真相源：改写时同步重算 images 列表
        q.images = json.dumps(extract_images(payload.reference_answer), ensure_ascii=False)
    if payload.images is not None:
        q.images = payload.images
    if payload.keywords is not None:
        q.keywords = payload.keywords
    db.commit()
    db.refresh(q)
    return {
        "status": "updated", "id": qid,
        "reference_answer": q.reference_answer,
        "images": q.images or "[]",
    }


@app.get("/api/categories", summary="分类列表")
def list_categories(db: Session = Depends(get_db)):
    """去重分类列表，供前端筛选 chips。"""
    rows = db.query(QUESTION_CATEGORY).distinct().all()
    cats = sorted({r[0] for r in rows if r[0]})
    return cats


@app.get("/api/categories/detail", response_model=List[CategoryDetailOut], summary="分类详情列表")
def list_category_details(db: Session = Depends(get_db)):
    """分类详情：名称、题目数量、图标，供前端面试鸭风格卡片网格。"""
    rows = (
        db.query(QUESTION_CATEGORY, func.count(models.Question.id))
        .group_by(QUESTION_CATEGORY)
        .all()
    )
    mastered_rows = (
        db.query(QUESTION_CATEGORY, func.count(models.QuestionMastery.id))
        .join(models.QuestionMastery, models.QuestionMastery.question_id == models.Question.id)
        .group_by(QUESTION_CATEGORY)
        .all()
    )
    mastered_map = {(r[0] or "未分类"): int(r[1] or 0) for r in mastered_rows}
    return sorted(
        [{
            "name": r[0] or "未分类",
            "count": r[1],
            "mastered_count": mastered_map.get(r[0] or "未分类", 0),
            "icon": _category_icon(r[0]),
            "description": _category_description(r[0]),
        } for r in rows],
        key=lambda x: (-x["count"], x["name"]),
    )


@app.get("/api/tags", summary="标签列表")
def list_tags(db: Session = Depends(get_db)):
    """所有题目标签聚合（去重排序）。"""
    rows = db.query(models.Question.tags).all()
    tags = set()
    for r in rows:
        if r[0]:
            tags.update(t.strip() for t in r[0].split(",") if t.strip())
    return sorted(tags)


def _random_order(db: Session):
    bind = db.get_bind()
    dialect = bind.dialect.name if bind is not None else ""
    return func.rand() if dialect == "mysql" else func.random()


@app.get("/api/questions/random", summary="随机抽题")
def random_question(db: Session = Depends(get_db)):
    """取一道题用于练习（优先待复习，否则真正随机，避免始终同一题）。"""
    rand_expr = _random_order(db)
    q = (
        db.query(models.Question)
        .join(models.ReviewSchedule, models.ReviewSchedule.question_id == models.Question.id)
        .filter(
            models.ReviewSchedule.status == "pending",
            models.ReviewSchedule.next_review_at <= utcnow_naive(),
        )
        .order_by(rand_expr)
        .first()
    )
    if not q:
        q = db.query(models.Question).order_by(rand_expr).first()
    if not q:
        raise HTTPException(status_code=404, detail="题库为空，请先导入题目")
    return {"id": q.id, "category": q.category, "platform": q.platform,
            "tags": q.tags, "question_text": q.question_text}


def _practice_out(q, total, remaining, round_complete):
    return {
        "id": q.id,
        "category": q.category,
        "platform": q.platform,
        "tags": q.tags,
        "question_text": q.question_text,
        "total": total,
        "remaining": remaining,
        "round_complete": round_complete,
    }


# ----------------------------- 刷题模式（取下一题） -----------------------------
@app.get("/api/practice/next", summary="刷题模式·取下一题")
def practice_next(
    mode: str = "random",
    category: str = "",
    categories: str = "",
    seen_ids: str = "",
    offset: int = 0,
    exclude_mastered: bool = True,
    db: Session = Depends(get_db),
):
    """刷题模式取题。

    mode:
      - random：在本题范围内随机抽题，自动排除本轮已见过的题目；只有当范围内题目"全部刷完"后才重置，
        重置时尽量不重复刚刷到的那一道（范围>1 时）。
      - sequential：按 id 升序依次出题，到末尾后循环回到开头（开启新的一轮）。
    category: 单分类（如 "MySQL"）；categories: 逗号分隔的多分类（优先级高于 category）。
    seen_ids: random 模式下本轮已见题目 id（逗号分隔），用于去重。
    offset: sequential 模式下的序号（0 基），服务端自动对总数取模。
    """
    recent_ids = [int(token) for part in seen_ids.split(",")
                  if (token := part.strip()).isascii() and token.isdigit() and len(token) <= 19]
    return _next_question(db, category, categories, mode, offset, recent_ids, exclude_mastered=exclude_mastered)


class PracticeHistory(BaseModel):
    seen_ids: list[int] = Field(default_factory=list)


@app.post("/api/practice/next", summary="随机刷题（长历史列表）")
def practice_next_with_history(payload: PracticeHistory, category: str = "", categories: str = "",
                               exclude_mastered: bool = True,
                               db: Session = Depends(get_db)):
    return _next_question(db, category, categories, "random", 0, payload.seen_ids, exclude_mastered=exclude_mastered)


def _next_question(db, category, categories, mode, offset, recent_ids, exclude_mastered: bool = True):
    q = db.query(models.Question)
    cat_list = [c.strip() for c in categories.split(",") if c.strip()] if categories else []
    if cat_list:
        q = q.filter(QUESTION_CATEGORY.in_(cat_list))
    elif category:
        q = q.filter(QUESTION_CATEGORY == category)
    unfiltered_total = q.count() if exclude_mastered else 0
    if exclude_mastered:
        mastered_sq = db.query(models.QuestionMastery.question_id)
        q = q.filter(~models.Question.id.in_(mastered_sq))
    ordered = q.order_by(models.Question.id.asc())
    empty_msg = (
        "该范围内题目已全部斩完，可在「已斩题」中恢复"
        if exclude_mastered and unfiltered_total > 0
        else "该范围内没有题目，换一个分类试试"
    )
    if mode == "sequential":
        total = q.count()
        if not total:
            raise HTTPException(status_code=404, detail=empty_msg)
        idx = offset % total
        question = ordered.offset(idx).first()
        if question is None:
            raise HTTPException(409, "题库已更新，请重试")
        return _practice_out(question, total, total - idx - 1, offset >= total and idx == 0)

    available = [row.id for row in q.with_entities(models.Question.id)]
    if not available:
        raise HTTPException(404, empty_msg)
    seen = set(recent_ids)
    candidates = [qid for qid in available if qid not in seen]
    new_round = not candidates
    if new_round:
        in_scope = set(available)
        last_id = next(qid for qid in reversed(recent_ids) if qid in in_scope)
        candidates = [qid for qid in available if qid != last_id] or available
    question = db.get(models.Question, random.choice(candidates))
    if question is None:
        raise HTTPException(409, "题库已更新，请重试")
    remaining = len(available) - 1 if new_round else len(candidates) - 1
    return _practice_out(question, len(available), remaining, new_round)


# ----------------------------- 提交作答（触发判题） -----------------------------
@app.get("/api/submissions/{submission_id}/judgment", summary="查看本次作答的最新判题结果")
def submission_judgment(submission_id: int, response: Response, db: Session = Depends(get_db)):
    submission = db.get(models.Submission, submission_id)
    if submission is None:
        raise HTTPException(404, "作答记录不存在")
    response.headers["Cache-Control"] = "no-store"
    return {"submission_id": submission.id, "is_correct": submission.is_correct,
            "source": submission.judge_by or "", "explanation": submission.explanation or ""}


@app.post("/api/answer", response_model=AnswerOut, summary="提交作答")
async def answer(payload: AnswerIn, db: Session = Depends(get_db)):
    claim, cached = begin_request(db, "answer", payload)
    if cached is not None:
        return cached
    try:
        snapshot = db.query(models.Question.question_text, models.Question.reference_answer,
                            models.Question.created_at).filter_by(id=payload.question_id).first()
        if snapshot is None:
            raise HTTPException(404, "题目不存在")
        # 只携带值快照到远端调用，不跨 await 持有读事务或 ORM 对象。
        question_text, reference_answer, created_at = tuple(snapshot)
        db.rollback()
        is_correct, explanation, error_reason, source = await judge_with_lease(
            db, claim, judge(question_text, reference_answer, payload.user_answer))
        exists = db.query(models.Question).filter_by(id=payload.question_id).update(
            {"id": models.Question.id}, synchronize_session=False)
        q = db.get(models.Question, payload.question_id) if exists else None
        # SQLite 旧库时间有多种文本格式，锁定后按解析出的时间比较。
        if q is None or q.created_at != created_at:
            raise HTTPException(404, "题目已删除，无法保存本次作答")
        sid = _persist_answer_result(db, q, payload.user_answer, is_correct, explanation,
                                     error_reason or "", source, judge_input=(question_text, reference_answer))
        response = {"submission_id": sid, "is_correct": is_correct, "explanation": explanation,
                    "error_reason": error_reason or "", "source": source,
                    "reference_answer": reference_answer or ""}
        finish_request(db, claim, response)
        db.commit()
        return response
    except BaseException:
        release_request(db, claim)
        raise


# ----------------------------- 智能组卷：一次性提交 -----------------------------
@app.post("/api/quiz/submit", response_model=QuizSubmitOut, summary="整卷一次性提交判题")
async def quiz_submit(payload: QuizSubmitIn, db: Session = Depends(get_db)):
    """智能组卷/模拟面试场景：把整卷题目 + 用户答案一次性提交，并发判题、串行写库。

    返回与提交顺序对齐的判题结果列表（含参考答案），前端用于整卷复盘展示。
    """
    import asyncio as _asyncio

    items = payload.items or []
    if not items:
        return {"results": []}
    if len(items) > MAX_QUIZ_ITEMS:
        raise HTTPException(
            status_code=422,
            detail=f"单次试卷最多提交 {MAX_QUIZ_ITEMS} 道题",
        )

    # 1) 一次性取出所有题目（避免 N 次单查）
    qids = [it.question_id for it in items]
    if len(set(qids)) != len(qids):
        raise HTTPException(status_code=422, detail="同一份试卷不能重复提交同一道题")
    claim, cached = begin_request(db, "quiz", payload)
    if cached is not None:
        return cached
    try:
        snapshots = {row.id: (row.question_text, row.reference_answer, row.created_at)
                     for row in db.query(models.Question.id, models.Question.question_text,
                                         models.Question.reference_answer, models.Question.created_at)
                     .filter(models.Question.id.in_(qids)).all()}
        db.rollback()
        judge_semaphore = _asyncio.Semaphore(MAX_CONCURRENT_JUDGES)

        async def _one(item):
            snapshot = snapshots.get(item.question_id)
            if snapshot is None or not item.user_answer.strip():
                return None
            async with judge_semaphore:
                return await judge(snapshot[0], snapshot[1], item.user_answer)

        results = await judge_with_lease(
            db, claim, _asyncio.gather(*[_one(item) for item in items], return_exceptions=True))
        # 稳定顺序锁定仍存在的题，避免两份重叠试卷逆序锁定造成死锁。
        existing = []
        for qid in sorted(snapshots):
            if db.query(models.Question).filter_by(id=qid).update(
                {"id": models.Question.id}, synchronize_session=False):
                existing.append(qid)
        qmap = {q.id: q for q in db.query(models.Question).filter(models.Question.id.in_(existing))
                if q.created_at == snapshots[q.id][2]}
        out_results = []
        for item, result in zip(items, results):
            q = qmap.get(item.question_id)
            if q is None:
                out_results.append(QuizResultItem(question_id=item.question_id, explanation="题目不存在",
                                                 error_reason="question_missing", user_answer=item.user_answer))
                continue
            reference = snapshots[q.id][1] or ""
            if result is None:
                out_results.append(QuizResultItem(question_id=q.id, explanation="未作答",
                                                 reference_answer=reference, user_answer=item.user_answer))
                continue
            if isinstance(result, BaseException):
                result = (None, "判题服务暂不可用", "judge_exception", "pending")
            is_correct, explanation, error_reason, source = result
            sid = _persist_answer_result(db, q, item.user_answer, is_correct, explanation,
                                         error_reason or "", source, judge_input=snapshots[q.id][:2])
            out_results.append(QuizResultItem(question_id=q.id, submission_id=sid, is_correct=is_correct,
                                             explanation=explanation or "", error_reason=error_reason or "",
                                             judge_by=source or "", reference_answer=reference,
                                             user_answer=item.user_answer))
        response = {"results": [item.model_dump() for item in out_results]}
        finish_request(db, claim, response)
        db.commit()
        return response
    except BaseException:
        release_request(db, claim)
        raise


# ----------------------------- 热力图数据 -----------------------------
@app.get("/api/activity", summary="热力图数据")
def get_activity(db: Session = Depends(get_db)):
    rows = db.query(models.Activity).order_by(models.Activity.day).all()
    return [
        {"day": a.day.isoformat(), "answered": a.answered or 0,
         "correct": a.correct or 0, "wrong": a.wrong or 0}
        for a in rows
    ]


# ----------------------------- 错题本 -----------------------------
def _wrong_book_query(
    db: Session,
    *,
    category: str = "",
    only_reviewing: bool = False,
    error_reason: str = "",
):
    """错题本列表、Markdown 与 PDF 导出共用的统一筛选查询。"""
    query = db.query(models.WrongBook, models.Question).join(
        models.Question, models.WrongBook.question_id == models.Question.id
    )
    if category:
        query = query.filter(QUESTION_CATEGORY == category)
    if only_reviewing:
        query = query.filter(models.WrongBook.mastery != "mastered")
    if error_reason:
        query = query.filter(models.WrongBook.error_reason.contains(error_reason))
    return query


@app.get("/api/wrong-book", summary="错题本列表")
def get_wrong_book(
    category: str = "",
    only_reviewing: bool = False,
    error_reason: str = "",
    group_by_reason: bool = False,
    db: Session = Depends(get_db),
):
    """错题本列表；group_by_reason=true 时按错误原因聚类返回。"""
    query = _wrong_book_query(
        db, category=category, only_reviewing=only_reviewing, error_reason=error_reason
    )

    if group_by_reason:
        rows = query.order_by(models.WrongBook.error_reason).all()
        groups = {}
        for wb, q in rows:
            key = wb.error_reason.strip() if wb.error_reason else "未归类"
            groups.setdefault(key, []).append({
                "question_id": q.id,
                "category": q.category,
                "platform": q.platform,
                "question_text": q.question_text,
                "reference_answer": q.reference_answer,
                "first_wrong_at": wb.first_wrong_at.isoformat() if wb.first_wrong_at else "",
                "wrong_count": wb.wrong_count or 1,
                "last_user_answer": wb.last_user_answer,
                "mastery": wb.mastery,
                "error_reason": wb.error_reason,
            })
        return {"groups": [{"reason": k, "items": v} for k, v in groups.items()]}

    rows = query.order_by(func.coalesce(models.WrongBook.wrong_count, 0).desc(), models.WrongBook.id.desc()).all()
    result = []
    for wb, q in rows:
        result.append({
            "question_id": q.id,
            "category": q.category,
            "platform": q.platform,
            "question_text": q.question_text,
            "reference_answer": q.reference_answer,
            "first_wrong_at": wb.first_wrong_at.isoformat() if wb.first_wrong_at else "",
            "wrong_count": wb.wrong_count or 1,
            "last_user_answer": wb.last_user_answer,
            "error_reason": wb.error_reason,
            "mastery": wb.mastery,
        })
    return result


@app.post("/api/wrong-book/{question_id}/master", summary="标记已掌握")
def mark_mastered(question_id: int, db: Session = Depends(get_db)):
    if not db.query(models.Question).filter_by(id=question_id).update(
            {"id": models.Question.id}, synchronize_session=False):
        raise HTTPException(404, "题目不存在")
    wb = db.query(models.WrongBook).filter(models.WrongBook.question_id == question_id).first()
    if not wb:
        raise HTTPException(status_code=404, detail="错题不存在")
    wb.mastery = "mastered"
    wb.updated_at = utcnow_naive()
    rs = db.query(models.ReviewSchedule).filter(models.ReviewSchedule.question_id == question_id).first()
    if rs:
        rs.status = "done"
        if normalize_schedule_mode(rs.schedule_mode) != "sm2":
            rs.stage = len(get_steps(get_settings(db).ebbinghaus_steps)) + 1
        rs.version = (rs.version or 0) + 1
    db.commit()
    return {"status": "mastered"}


class PDF(FPDF):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._font_path = self._find_font()
        if self._font_path:
            self.add_font("Custom", "", self._font_path)
            self.add_font("Custom", "B", self._font_path)
        self.set_margins(15, 15, 15)

    def _find_font(self):
        candidates = []
        if sys.platform == "win32":
            candidates = [
                r"C:\Windows\Fonts\simhei.ttf",
                r"C:\Windows\Fonts\simsun.ttc",
                r"C:\Windows\Fonts\msyh.ttc",
                r"C:\Windows\Fonts\msyhbd.ttc",
            ]
        elif sys.platform == "darwin":
            candidates = [
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc",
            ]
        else:
            candidates = [
                "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def header(self):
        self.set_font("Custom", "B", 14)
        self.cell(0, 10, "错题本导出", new_x="LMARGIN", new_y="NEXT", align="C")
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("Custom", "", 9)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"第 {self.page_no()} 页", align="C")


@app.get("/api/wrong-book/export-pdf", summary="导出错题本 PDF")
def export_wrong_book_pdf(
    category: str = "",
    only_reviewing: bool = False,
    error_reason: str = "",
    download: bool = False,
    db: Session = Depends(get_db),
):
    """导出当前错题本为 PDF；支持与错题本一致的筛选，download=true 直接返回二进制流避免共享文件竞争。

    排版：每题一个分隔区块，题号 + 题目（蓝）+ 你的答案（红）+ 参考答案（黑）+
    错误原因（灰），题间画浅灰横线分页美观。
    """
    query = _wrong_book_query(
        db, category=category, only_reviewing=only_reviewing, error_reason=error_reason
    )
    rows = query.order_by(
        func.coalesce(models.WrongBook.wrong_count, 0).desc(), models.WrongBook.id.desc()
    ).all()

    pdf = PDF()
    if not pdf._font_path:
        raise HTTPException(status_code=500, detail="未找到可用的中文字体，请安装 simhei/simsun 字体")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    w = pdf.w - pdf.l_margin - pdf.r_margin
    LINE_H = 7.5           # 行高（mm），10.5pt 中文舒适行高
    TITLE_H = 9            # 标题行高
    BLOCK_GAP = 4          # 区块间留白（mm）
    SEP_Y_OFFSET = 1.5     # 分隔线距上下区块的间距

    def ensure_space(need_mm: float):
        """剩余纵向空间不够时显式换页，避免 fpdf2 越界截断。"""
        if pdf.get_y() + need_mm > pdf.h - pdf.b_margin:
            pdf.add_page()

    def write_block(text: str, h: float = LINE_H):
        """安全写一段：用 multi_cell + 显式 new_x/new_y 自动归位，避免 write 后的 X/Y 漂移。
        multi_cell 已知在长文本时偶有越界，这里靠 ensure_space 提前换页兜底。
        """
        if not text:
            return
        ensure_space(h * 2)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w, h, text, new_x="LMARGIN", new_y="NEXT", align="L")

    def draw_separator():
        """题间分隔线（浅灰 0.3pt）。"""
        y = pdf.get_y() + SEP_Y_OFFSET
        if y + SEP_Y_OFFSET + 1 > pdf.h - pdf.b_margin:
            return  # 接近页底就别画了，避免线落到新页
        pdf.set_draw_color(200, 200, 200)
        pdf.set_line_width(0.3)
        pdf.line(pdf.l_margin, y, pdf.l_margin + w, y)
        pdf.set_draw_color(0, 0, 0)
        pdf.set_line_width(0.2)
        pdf.ln(BLOCK_GAP)

    if not rows:
        pdf.set_text_color(100, 100, 100)
        pdf.set_font("Custom", "", 11)
        write_block("当前筛选条件下暂无错题。")

    for idx, (wb, q) in enumerate(rows, 1):
        # 标题行：第 N 题 · 分类 · 错误 X 次（深灰加粗）
        ensure_space(TITLE_H * 3)
        pdf.set_text_color(60, 60, 60)
        pdf.set_font("Custom", "B", 12)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, TITLE_H, f"第 {idx} 题 · [{q.category or '未分类'}] · 错误 {wb.wrong_count or 1} 次",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

        # 题目（蓝色加粗）
        pdf.set_text_color(20, 60, 120)
        pdf.set_font("Custom", "B", 10.5)
        write_block("题目：" + (q.question_text or ""))

        # 你的答案（红色）
        pdf.set_text_color(180, 30, 30)
        pdf.set_font("Custom", "", 10.5)
        write_block("你的答案：" + (wb.last_user_answer or "（空）"))

        # 参考答案（黑色，10pt，避免太密）
        pdf.set_text_color(30, 30, 30)
        pdf.set_font("Custom", "", 10)
        write_block("参考答案：" + (q.reference_answer or "（暂无）"))

        # 错误原因（灰色小号）
        if wb.error_reason:
            pdf.set_text_color(120, 120, 120)
            pdf.set_font("Custom", "", 9.5)
            write_block("错误原因：" + wb.error_reason)

        # 还原默认样式 + 分隔线
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Custom", "", 10)
        draw_separator()

    content = bytes(pdf.output())
    if download:
        return Response(
            content=content,
            media_type="application/pdf",
            headers={
                "Content-Disposition": "attachment; filename=wrong_book_export.pdf",
                "Cache-Control": "no-store",
                "X-Export-Count": str(len(rows)),
            },
        )
    out_path = os.path.join(BASE_DIR, "data", "wrong_book_export.pdf")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # 长答案可跨页；完整生成后再替换，下载请求不会读到半个 PDF。
    with NamedTemporaryFile(dir=os.path.dirname(out_path), delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        temp_path.write_bytes(content)
        os.replace(temp_path, out_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return {"download_url": "/data/wrong_book_export.pdf", "count": len(rows)}


@app.get("/api/wrong-book/export-md", summary="导出错题本 Markdown")
def export_wrong_book_md(
    category: str = "",
    only_reviewing: bool = False,
    error_reason: str = "",
    group_by_reason: bool = False,
    db: Session = Depends(get_db),
):
    """导出当前错题本为 Markdown（含题目与参考答案），便于打印背诵。"""
    query = _wrong_book_query(
        db, category=category, only_reviewing=only_reviewing, error_reason=error_reason
    )

    zh = {"mastered": "已掌握", "learning": "学习中", "reviewing": "复习中"}
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines: list[str] = []

    if group_by_reason:
        rows = query.order_by(models.WrongBook.error_reason).all()
        groups: dict = {}
        for wb, q in rows:
            key = (wb.error_reason or "").strip() or "未归类"
            groups.setdefault(key, []).append((wb, q))
        lines = ["# 错题本导出（按错误原因分组）", "", f"> 共 {len(rows)} 题 · 导出时间 {now}", ""]
        for reason, items in groups.items():
            lines.append(f"## 错误原因：{reason}（{len(items)} 题）")
            lines.append("")
            for i, (wb, q) in enumerate(items, 1):
                lines += _md_item(i, q, wb, zh)
    else:
        rows = query.order_by(func.coalesce(models.WrongBook.wrong_count, 0).desc(), models.WrongBook.id.desc()).all()
        lines = ["# 错题本导出", "", f"> 共 {len(rows)} 题 · 导出时间 {now}", ""]
        for i, (wb, q) in enumerate(rows, 1):
            lines += _md_item(i, q, wb, zh)

    md = "\n".join(lines)
    return Response(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=wrong_book_export.md"},
    )


def _md_item(idx: int, q, wb, zh: dict) -> list:
    out = [
        f"## {idx}. [{q.category or '未分类'}] {q.question_text}",
        "",
        f"- **错误次数**：{wb.wrong_count or 1}",
        f"- **掌握状态**：{zh.get(wb.mastery, wb.mastery)}",
        f"- **你的答案**：{wb.last_user_answer or '（空）'}",
    ]
    if wb.error_reason:
        out.append(f"- **错误原因**：{wb.error_reason}")
    out += ["", "**参考答案：**", "", q.reference_answer or "（暂无参考答案）", "", "---", ""]
    return out


# ----------------------------- 待复习 & 复习反馈 -----------------------------
@app.get("/api/review/due", summary="待复习列表")
def get_due(response: Response, limit: int = 0, db: Session = Depends(get_db)):
    active_mode_sq = (
        db.query(models.Settings.schedule_mode)
        .order_by(models.Settings.id)
        .limit(1)
        .scalar_subquery()
    )
    due_q = db.query(models.ReviewSchedule, models.Question, models.WrongBook, active_mode_sq).join(
        models.Question, models.Question.id == models.ReviewSchedule.question_id,
    ).outerjoin(
        models.WrongBook, models.WrongBook.question_id == models.ReviewSchedule.question_id,
    ).filter(
        models.ReviewSchedule.status == "pending",
        models.ReviewSchedule.next_review_at <= utcnow_naive(),
    ).order_by(
        func.coalesce(models.ReviewSchedule.stage, 1).asc(),
        models.ReviewSchedule.next_review_at.asc(),
        models.ReviewSchedule.id.asc(),
    )
    if limit and limit > 0:
        total_due = int(due_q.count())
        due = due_q.limit(limit).all()
    else:
        due = due_q.all()
        total_due = len(due)
    response.headers["X-Review-Total-Due"] = str(total_due)
    result = []
    for r, q, wb, active_mode in due:
        result.append({
            "question_id": q.id,
            "stage": r.stage or 1,
            "review_count": r.review_count or 0,
            "status": r.status or "pending",
            "version": r.version or 0,
            "schedule_mode": normalize_schedule_mode(r.schedule_mode),
            "active_schedule_mode": normalize_schedule_mode(active_mode),
            "category": q.category,
            "question_text": q.question_text,
            "reference_answer": q.reference_answer,
            "last_user_answer": wb.last_user_answer if wb else "",
            "wrong_count": wb.wrong_count if wb else 0,
        })
    return result


@app.post("/api/review/{question_id}", summary="复习反馈")
def review_feedback(question_id: int, payload: ReviewFeedback, db: Session = Depends(get_db)):
    if not db.query(models.Question).filter_by(id=question_id).update(
            {"id": models.Question.id}, synchronize_session=False):
        raise HTTPException(404, "题目不存在")
    rs = db.query(models.ReviewSchedule).filter(models.ReviewSchedule.question_id == question_id).first()
    if not rs:
        raise HTTPException(status_code=404, detail="无复习计划")
    setting = get_settings(db)
    mode = normalize_schedule_mode(setting.schedule_mode)
    row_mode = normalize_schedule_mode(rs.schedule_mode)
    steps = get_steps(setting.ebbinghaus_steps)

    previous_stage = rs.stage or 1
    previous_count = rs.review_count or 0
    previous_status = rs.status or "pending"
    previous_version = rs.version or 0
    expected_mode = (
        payload.expected_schedule_mode.strip().lower()
        if payload.expected_schedule_mode is not None
        else None
    )
    if ((payload.expected_stage is not None and payload.expected_stage != previous_stage)
            or (payload.expected_review_count is not None and payload.expected_review_count != previous_count)
            or (payload.expected_status is not None and payload.expected_status != previous_status)
            or (payload.expected_version is not None and payload.expected_version != previous_version)
            or (expected_mode is not None and expected_mode != mode)):
        raise HTTPException(409, "复习记录或调度策略已更新，请刷新后重试")

    now = utcnow_naive()
    update_values = {
        "review_count": previous_count + 1,
        "last_reviewed_at": now,
        "schedule_mode": mode,
        "version": previous_version + 1,
    }
    remembered = payload.remembered if payload.quality is None else (payload.quality >= 3)
    if previous_status == "done" and remembered:
        # 已掌握记录保持已掌握，除非用户明确触发重新学习（remembered=False / quality < 3 或答错重开）。
        stage = max(previous_stage, len(steps) + 1) if mode == "ebbinghaus" else previous_stage
        status = "done"
        update_values.update({
            "stage": stage, "status": status, "next_review_at": rs.next_review_at,
            "schedule_mode": row_mode,
        })
    elif mode == "sm2":
        quality = payload.quality if payload.quality is not None else (4 if payload.remembered else 1)
        # 跨算法切换或从已掌握重新学习时，显式重置 SM-2 专属状态，保留累计复习次数和历史时间。
        if row_mode != "sm2" or previous_status == "done":
            prev_reps = 0
            prev_interval = 0
            prev_ef = DEFAULT_EASE_FACTOR
        else:
            prev_reps = max(0, int(rs.sm2_repetitions or 0))
            prev_interval = max(0, int(rs.interval_days or 0))
            prev_ef = rs.ease_factor if rs.ease_factor is not None else DEFAULT_EASE_FACTOR
        new_reps, new_interval, new_ef = sm2_next(prev_reps, prev_interval, prev_ef, quality)
        stage = new_reps + 1
        status = "pending"
        next_at = next_review_after_days(new_interval, base=now)
        update_values.update({
            "stage": stage, "status": status, "next_review_at": next_at,
            "sm2_repetitions": new_reps, "interval_days": new_interval, "ease_factor": new_ef,
        })
    else:
        # 从 SM-2 切回固定艾宾浩斯或从已掌握重学时，不把 SM-2 连胜次数当成固定阶梯，重置为第 1 阶梯起步并清理旧 EF。
        base_stage = 1 if (row_mode != "ebbinghaus" or previous_status == "done") else previous_stage
        stage = advance_stage(base_stage, remembered, steps)
        status = "done" if is_mastered(stage, steps) else "pending"
        next_at = rs.next_review_at if status == "done" else next_review_for_stage(stage, steps, base=now)
        update_values.update({
            "stage": stage, "status": status, "next_review_at": next_at,
            "sm2_repetitions": 0, "interval_days": 0, "ease_factor": DEFAULT_EASE_FACTOR,
        })

    changed = db.query(models.ReviewSchedule).filter(
        models.ReviewSchedule.id == rs.id,
        func.coalesce(models.ReviewSchedule.stage, 1) == previous_stage,
        func.coalesce(models.ReviewSchedule.review_count, 0) == previous_count,
        func.coalesce(models.ReviewSchedule.status, "pending") == previous_status,
        func.coalesce(models.ReviewSchedule.version, 0) == previous_version,
    ).update(update_values, synchronize_session=False)
    if not changed:
        raise HTTPException(409, "复习记录已更新，请刷新后重试")
    db.refresh(rs)

    wb = db.query(models.WrongBook).filter(models.WrongBook.question_id == question_id).first()
    if wb:
        wb.mastery = "mastered" if status == "done" else "reviewing"
        wb.updated_at = rs.last_reviewed_at
    if not remembered:
        db.query(models.QuestionMastery).filter(
            models.QuestionMastery.question_id == question_id
        ).delete(synchronize_session=False)
    db.commit()
    result = {
        "stage": rs.stage, "status": rs.status,
        "version": rs.version or 0,
        "next_review_at": rs.next_review_at.isoformat() if rs.next_review_at else "",
        "schedule_mode": normalize_schedule_mode(rs.schedule_mode),
        "suggest_master": bool(remembered and ((rs.stage or 1) >= 4 or rs.status == "done")),
    }
    if mode == "sm2":
        result["interval_days"] = rs.interval_days
        result["ease_factor"] = rs.ease_factor
        result["sm2_repetitions"] = rs.sm2_repetitions
    return result


# ----------------------------- 设置 -----------------------------
@app.get("/api/settings", summary="读取设置")
def read_settings(db: Session = Depends(get_db)):
    s = get_settings(db)
    db.commit()
    return {"email": s.email, "push_time": s.push_time,
            "ebbinghaus_steps": s.ebbinghaus_steps, "app_base_url": s.app_base_url,
            "schedule_mode": normalize_schedule_mode(s.schedule_mode)}


@app.post("/api/settings", summary="更新设置")
def update_settings(payload: SettingsIn, db: Session = Depends(get_db)):
    # 先验证，再读取/创建 Settings 行；错误输入不会写入半截配置。
    push_time, steps, schedule_mode = _validated_schedule_settings(payload)
    s = get_settings(db)
    s.email = payload.email
    s.push_time = push_time
    s.ebbinghaus_steps = steps
    s.app_base_url = (payload.app_base_url or DEFAULT_APP_BASE_URL).strip()
    if schedule_mode is not None:
        s.schedule_mode = schedule_mode
    db.commit()
    # 调度器每分钟读取持久化时间，无需为当前 worker 改写 cron。
    return {"status": "updated"}


# ----------------------------- 智能组卷 -----------------------------
@app.get("/api/quiz/generate", summary="智能组卷")
def quiz_generate(
    count: int = 10,
    category: str = "",
    company: str = "",
    mode: str = "weak",          # weak（薄弱优先）| mixed（混合）| random（纯随机）
    db: Session = Depends(get_db),
):
    """智能组卷：按薄弱点或目标公司生成一套题目。

    - mode=weak：优先从错题本（按错误次数降序）抽取，不足部分随机补足；
    - mode=mixed：一半薄弱题 + 一半随机；
    - mode=random：范围（分类/公司）内纯随机。
    company 命中 platform 字段（如「字节」「美团」）。
    返回题目列表（id/category/platform/tags/question_text）。
    """
    count = max(1, min(int(count), MAX_QUIZ_ITEMS))
    base = db.query(models.Question)
    if category:
        base = base.filter(QUESTION_CATEGORY == category)
    if company:
        base = base.filter(models.Question.platform.ilike("%" + company + "%"))
    all_ids = [r[0] for r in base.with_entities(models.Question.id).all()]
    if not all_ids:
        raise HTTPException(status_code=404, detail="该范围内没有题目，换个分类或公司试试")

    weak_ids = []
    if mode in ("weak", "mixed"):
        wb = (
            db.query(models.WrongBook)
            .filter(models.WrongBook.question_id.in_(all_ids),
                    func.coalesce(models.WrongBook.mastery, "") != "mastered")
            .order_by(func.coalesce(models.WrongBook.wrong_count, 0).desc(), models.WrongBook.id)
            .all()
        )
        weak_ids = [w.question_id for w in wb]

    if mode == "weak":
        picked = weak_ids[:count]
        picked_set = set(picked)
        rest = [i for i in all_ids if i not in picked_set]
        random.shuffle(rest)
        picked += rest[: count - len(picked)]
    elif mode == "mixed":
        half = count // 2
        picked = list(weak_ids[:half])
        picked_set = set(picked)
        rest = [i for i in all_ids if i not in picked_set]
        random.shuffle(rest)
        picked += rest[: count - len(picked)]
    else:  # random
        rest = list(all_ids)
        random.shuffle(rest)
        picked = rest[:count]

    # 去重且保留顺序
    seen = set()
    picked = [i for i in picked if not (i in seen or seen.add(i))]
    qs = db.query(models.Question).filter(models.Question.id.in_(picked)).all()
    qs.sort(key=lambda q: picked.index(q.id))
    return [
        {"id": q.id, "category": q.category, "platform": q.platform,
         "tags": q.tags, "question_text": q.question_text, "difficulty": q.difficulty}
        for q in qs
    ]


# ----------------------------- 社区面经 -----------------------------
@app.get("/api/experiences", response_model=List[InterviewExpOut], summary="面经列表")
def list_experiences(company: str = "", db: Session = Depends(get_db)):
    """面经列表（按时间倒序）；company 可模糊筛选。"""
    q = db.query(models.InterviewExp)
    if company:
        q = q.filter(models.InterviewExp.company.ilike("%" + company + "%"))
    rows = q.order_by(models.InterviewExp.created_at.desc()).all()
    return [
        {"id": e.id, "company": e.company, "role": e.role, "position": e.position,
         "offer_result": e.offer_result, "content": e.content, "questions": e.questions,
         "created_at": e.created_at.isoformat() if e.created_at else ""}
        for e in rows
    ]


@app.post("/api/experiences", response_model=InterviewExpOut, summary="添加面经")
def add_experience(payload: InterviewExpIn, db: Session = Depends(get_db)):
    """添加一条面经。"""
    if not payload.company or not payload.content:
        raise HTTPException(status_code=422, detail="公司和经历描述必填")
    e = models.InterviewExp(
        company=payload.company, role=payload.role, position=payload.position,
        offer_result=payload.offer_result, content=payload.content, questions=payload.questions,
        created_at=utcnow_naive(),
    )
    db.add(e)
    db.commit()
    db.refresh(e)
    return {"id": e.id, "company": e.company, "role": e.role, "position": e.position,
            "offer_result": e.offer_result, "content": e.content, "questions": e.questions,
            "created_at": e.created_at.isoformat() if e.created_at else ""}


# ----------------------------- 管理后台 API（/admin） -----------------------------
# A. 题目管理：删除 / 导出 / 批量导入
@app.delete("/api/questions/{qid}", summary="删除题目")
def delete_question(qid: int, db: Session = Depends(get_db)):
    """删除题目并清理可级联数据；作答记录保留用于历史统计。"""
    q = db.query(models.Question).filter(models.Question.id == qid).first()
    if not q:
        raise HTTPException(status_code=404, detail="题目不存在")
    db.query(models.Question).filter_by(id=qid).update({"id": models.Question.id}, synchronize_session=False)
    db.query(models.Submission).filter(
        models.Submission.question_id == qid, models.Submission.judge_by == "pending",
    ).update({"judge_by": "cancelled", "explanation": "题目已删除，已停止判题"}, synchronize_session=False)
    db.query(JudgmentRetry).filter(JudgmentRetry.submission_id.in_(
        db.query(models.Submission.id).filter(models.Submission.question_id == qid),
    )).delete(synchronize_session=False)
    db.query(models.WrongBook).filter(models.WrongBook.question_id == qid).delete()
    db.query(models.ReviewSchedule).filter(models.ReviewSchedule.question_id == qid).delete()
    db.query(models.QuestionNote).filter(models.QuestionNote.question_id == qid).delete()
    db.query(models.QuestionMastery).filter(models.QuestionMastery.question_id == qid).delete()
    db.delete(q)
    db.commit()
    return {"status": "deleted", "id": qid}


@app.get("/api/questions/export", summary="导出题目（JSON）")
def export_questions(
    keyword: str = "", category: str = "", difficulty: int = 0,
    tags: str = "", db: Session = Depends(get_db), level: int = 0,
):
    """导出满足条件的题目为 JSON（供批量备份/迁移）。"""
    q = _filtered_questions(db, keyword, category, difficulty, level, tags)
    data = []
    for row in q.order_by(models.Question.id):
        item = _question_out(row, include_reference_answer=True)
        del item["id"]
        data.append(item)
    body = json.dumps(data, ensure_ascii=False, indent=2)
    return Response(
        content=body, media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=questions_export.json"},
    )


def _filtered_questions(db, keyword, category, difficulty, level, tags):
    q = db.query(models.Question)
    if keyword:
        q = q.filter(
            models.Question.question_text.contains(keyword)
            | models.Question.reference_answer.contains(keyword)
        )
    if category:
        q = q.filter(QUESTION_CATEGORY == category)
    if difficulty:
        q = q.filter(models.Question.difficulty == difficulty)
    if level == 1:
        q = q.filter(models.Question.difficulty <= 2)
    elif level == 2:
        q = q.filter(models.Question.difficulty == 3)
    elif level == 3:
        q = q.filter(models.Question.difficulty >= 4)
    return _tag_filter(q, tags)


@app.post("/api/questions/import-json", summary="批量导入题目（JSON 数组）")
def import_questions_json(payload: QuestionImportList, db: Session = Depends(get_db)):
    """接收 {items:[{platform,category,tags,question_text,reference_answer,difficulty}]}，
    按题面去重后批量入库。"""
    return _import_questions(payload.items, db)


# B. 分类管理：元数据 + 重命名 / 合并 / 删除
def _category_meta_map(db: Session) -> dict:
    """name -> {icon, description}，来自 category_meta 表（覆盖默认值）。"""
    return {m.name: {"icon": m.icon, "description": m.description}
            for m in db.query(models.CategoryMeta).all()}


@app.get("/api/categories/meta", summary="分类元数据列表（含题数）")
def list_category_meta(db: Session = Depends(get_db)):
    """合并 questions 实际分类 与 category_meta 预置分类，返回 {name, icon, description, count}。"""
    counts = dict(
        db.query(QUESTION_CATEGORY, func.count(models.Question.id))
        .group_by(QUESTION_CATEGORY).all()
    )
    meta = _category_meta_map(db)
    names = set(counts.keys()) | set(meta.keys())
    out = []
    for name in names:
        nm = name or "未分类"
        m = meta.get(name, {})
        out.append({
            "name": nm,
            "count": counts.get(name, 0),
            "icon": m.get("icon") or _category_icon(name),
            "description": m.get("description") or _category_description(name),
        })
    return sorted(out, key=lambda x: (-x["count"], x["name"]))


@app.post("/api/categories/meta", summary="新增/更新分类元数据")
def upsert_category_meta(payload: dict, db: Session = Depends(get_db)):
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=422, detail="分类名必填")
    m = db.query(models.CategoryMeta).filter(models.CategoryMeta.name == name).first()
    if not m:
        m = models.CategoryMeta(name=name)
        db.add(m)
    if "icon" in payload:
        m.icon = payload.get("icon") or ""
    if "description" in payload:
        m.description = payload.get("description") or ""
    db.commit()
    db.refresh(m)
    return {"status": "ok", "name": m.name, "icon": m.icon, "description": m.description}


@app.put("/api/categories/meta/{name}", summary="更新分类图标/描述")
def update_category_meta(name: str, payload: dict, db: Session = Depends(get_db)):
    m = db.query(models.CategoryMeta).filter(models.CategoryMeta.name == name).first()
    if not m:
        m = models.CategoryMeta(name=name)
        db.add(m)
    if "icon" in payload:
        m.icon = payload.get("icon") or ""
    if "description" in payload:
        m.description = payload.get("description") or ""
    db.commit()
    db.refresh(m)
    return {"status": "ok", "name": m.name, "icon": m.icon, "description": m.description}


@app.post("/api/categories/rename", summary="重命名分类")
def rename_category(payload: dict, db: Session = Depends(get_db)):
    old = (payload.get("old_name") or "").strip()
    new = (payload.get("new_name") or "").strip()
    if not old or not new:
        raise HTTPException(status_code=422, detail="old_name 与 new_name 均必填")
    if old == new:
        return {"status": "renamed", "old": old, "new": new}
    db.query(models.Question).filter(QUESTION_CATEGORY == old).update(
        {models.Question.category: new}, synchronize_session=False)
    m = db.query(models.CategoryMeta).filter(models.CategoryMeta.name == old).first()
    if m:
        existing_new = db.query(models.CategoryMeta).filter(models.CategoryMeta.name == new).first()
        if existing_new and existing_new.id != m.id:
            db.delete(m)
        else:
            m.name = new
    db.commit()
    return {"status": "renamed", "old": old, "new": new}


@app.post("/api/categories/merge", summary="合并分类")
def merge_category(payload: dict, db: Session = Depends(get_db)):
    frm = (payload.get("from_name") or "").strip()
    to = (payload.get("to_name") or "").strip()
    if not frm or not to:
        raise HTTPException(status_code=422, detail="from_name 与 to_name 均必填")
    if frm == to:
        raise HTTPException(status_code=400, detail="源与目标不能相同")
    db.query(models.Question).filter(QUESTION_CATEGORY == frm).update(
        {models.Question.category: to}, synchronize_session=False)
    fm = db.query(models.CategoryMeta).filter(models.CategoryMeta.name == frm).first()
    if fm:
        tm = db.query(models.CategoryMeta).filter(models.CategoryMeta.name == to).first()
        if not tm:
            fm.name = to
        else:
            db.delete(fm)
    db.commit()
    return {"status": "merged", "from": frm, "to": to}


@app.delete("/api/categories/{name}", summary="删除分类（题目迁移到目标分类）")
def delete_category(name: str, target: str = "", db: Session = Depends(get_db)):
    """删除分类：名下题目迁移到 target（默认空串=未分类），并删除其元数据。"""
    tgt = (target or "").strip()
    if tgt == name:
        raise HTTPException(status_code=400, detail="目标分类不能与待删除分类相同")
    db.query(models.Question).filter(QUESTION_CATEGORY == name).update(
        {models.Question.category: tgt}, synchronize_session=False)
    db.query(models.CategoryMeta).filter(models.CategoryMeta.name == name).delete()
    db.commit()
    return {"status": "deleted", "name": name, "target": tgt}


# C. 面经管理 & 数据概览
@app.delete("/api/experiences/{eid}", summary="删除面经")
def delete_experience(eid: int, db: Session = Depends(get_db)):
    e = db.query(models.InterviewExp).filter(models.InterviewExp.id == eid).first()
    if not e:
        raise HTTPException(status_code=404, detail="面经不存在")
    db.delete(e)
    db.commit()
    return {"status": "deleted", "id": eid}


@app.get("/api/admin/stats", summary="管理后台统计数据")
def admin_stats(db: Session = Depends(get_db)):
    total_questions = db.query(models.Question).count()
    total_categories = db.query(QUESTION_CATEGORY).distinct().count()
    total_experiences = db.query(models.InterviewExp).count()
    total_submissions = db.query(models.Submission).count()
    correct = db.query(models.Submission).filter(models.Submission.is_correct == True).count()
    wrong = db.query(models.Submission).filter(models.Submission.is_correct == False).count()
    judged = correct + wrong
    accuracy = round(correct / judged * 100, 1) if judged else 0.0
    wrong_book_count = db.query(models.WrongBook).count()
    review_due = db.query(models.ReviewSchedule).filter(
        models.ReviewSchedule.status == "pending",
        models.ReviewSchedule.next_review_at <= utcnow_naive(),
    ).count()
    since = date.today() - timedelta(days=29)
    acts = db.query(models.Activity).filter(models.Activity.day >= since).all()
    activity = [{"day": a.day.isoformat(), "answered": a.answered or 0,
                 "correct": a.correct or 0, "wrong": a.wrong or 0} for a in acts]
    by_category = [
        {"name": r[0] or "未分类", "count": r[1]}
        for r in db.query(QUESTION_CATEGORY, func.count(models.Question.id))
        .group_by(QUESTION_CATEGORY)
        .order_by(func.count(models.Question.id).desc()).all()
    ]
    return {
        "total_questions": total_questions,
        "total_categories": total_categories,
        "total_experiences": total_experiences,
        "total_submissions": total_submissions,
        "correct_submissions": correct,
        "wrong_submissions": wrong,
        "accuracy": accuracy,
        "wrong_book_count": wrong_book_count,
        "review_due_count": review_due,
        "activity": activity,
        "by_category": by_category,
    }


# D. 成长中心（连续天数 / 成就徽章 / 学习报告 / 本月目标）
# 全部由现有表实时聚合，不引入冗余写入；仅 GrowthGoal 存储「本月目标题数」。
def _active_days(db):
    """返回有作答（answered>0）的日期集合，用于连续天数与成就计算。"""
    return {a.day for a in db.query(models.Activity).filter(models.Activity.answered > 0).all()}


def _compute_streak(active):
    """返回 (当前连胜, 最长连胜)。当天未作答但昨天有，则连胜仍计到昨天（可今日补卡）。"""
    if not active:
        return 0, 0
    days = sorted(active)
    longest = cur = 1
    for i in range(1, len(days)):
        if (days[i] - days[i - 1]).days == 1:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 1
    longest = max(longest, cur)
    today = date.today()
    if today in active:
        anchor = today
    elif (today - timedelta(days=1)) in active:
        anchor = today - timedelta(days=1)
    else:
        return 0, longest
    streak = 0
    d = anchor
    while d in active:
        streak += 1
        d -= timedelta(days=1)
    return streak, longest


def _range_stats(db, start, end):
    """聚合某日期区间内的作答量（来自 activity 表）。"""
    rows = db.query(
        func.sum(models.Activity.answered),
        func.sum(models.Activity.correct),
        func.sum(models.Activity.wrong),
    ).filter(models.Activity.day >= start, models.Activity.day <= end).first()
    a = int(rows[0] or 0)
    c = int(rows[1] or 0)
    w = int(rows[2] or 0)
    return {
        "answered": a,
        "correct": c,
        "wrong": w,
        "accuracy": round(c / (c + w) * 100, 1) if c + w else 0.0,
    }


def _focus_minutes(db, start_dt, end_dt):
    v = completed_focus(db, start_dt, end_dt).with_entities(func.sum(models.FocusSession.actual_minutes)).scalar()
    return int(v or 0)


class GrowthGoalSet(BaseModel):
    target: int = 100


@app.get("/api/growth/summary", summary="成长中心概览（连续天数/成就/报告）")
def growth_summary(db: Session = Depends(get_db)):
    today = date.today()
    active = _active_days(db)
    streak, longest = _compute_streak(active)

    total_subs = db.query(models.Submission).count()
    correct = db.query(models.Submission).filter(models.Submission.is_correct == True).count()
    cats_done = db.query(models.Question.category).join(
        models.Submission, models.Submission.question_id == models.Question.id
    ).filter(models.Question.category != "").distinct().count()
    cats_total = db.query(models.Question.category).filter(
        models.Question.category != "").distinct().count()
    reviews = int(db.query(func.sum(models.ReviewSchedule.review_count)).scalar() or 0)
    focus_done = db.query(models.FocusSession).filter(models.FocusSession.completed == True,
                                                      models.FocusSession.kind.in_(FOCUS_KINDS)).count()
    focus_min = int(db.query(func.sum(models.FocusSession.actual_minutes)).filter(
        models.FocusSession.completed == True, models.FocusSession.kind.in_(FOCUS_KINDS)).scalar() or 0)
    exp = db.query(models.InterviewExp).count()
    wrong_book = db.query(models.WrongBook).count()

    # 本月目标与进度
    cur_month = today.strftime("%Y-%m")
    goal_row = db.query(models.GrowthGoal).filter(models.GrowthGoal.month == cur_month).first()
    goal = goal_row.target if goal_row else 100
    month_start = today.replace(day=1)
    month_stats = _range_stats(db, month_start, today)
    month_answered = month_stats["answered"]

    ctx = dict(streak=streak, correct=correct, cats_done=cats_done, cats_total=cats_total,
               reviews=reviews, focus_done=focus_done, focus_min=focus_min, exp=exp,
               total_subs=total_subs, goal=goal, month_answered=month_answered)

    def badge(bid, name, icon, desc, unlocked, progress, target):
        return {"id": bid, "name": name, "icon": icon, "desc": desc,
                "unlocked": bool(unlocked), "progress": int(min(progress, target)),
                "target": int(target)}

    badges = [
        badge("first_step", "初心者", "🌱", "完成第一次作答", total_subs >= 1, total_subs, 1),
        badge("streak_7", "七日筑基", "🔥", "连续学习 7 天", streak >= 7, streak, 7),
        badge("streak_30", "月半如锋", "⚔️", "连续学习 30 天", streak >= 30, streak, 30),
        badge("streak_100", "百日磨剑", "🗡️", "连续学习 100 天", streak >= 100, streak, 100),
        badge("hundred", "百题斩", "💯", "累计答对 100 题", correct >= 100, correct, 100),
        badge("thousand", "千题斩", "🏆", "累计答对 1000 题", correct >= 1000, correct, 1000),
        badge("all_cats", "全分类通关", "🧭", "每个分类都练过",
              cats_total > 0 and cats_done >= cats_total, cats_done, max(cats_total, 1)),
        badge("reviewer", "复习大师", "🔁", "完成 100 次复习", reviews >= 100, reviews, 100),
        badge("focus50", "番茄达人", "🍅", "完成 50 个番茄", focus_done >= 50, focus_done, 50),
        badge("focus10h", "专注十时", "⏳", "累计专注 600 分钟", focus_min >= 600, focus_min, 600),
        badge("exp_sharer", "面经贡献", "📝", "分享 1 篇面经", exp >= 1, exp, 1),
        badge("goal_keeper", "目标达成", "🎯", "本月达成目标题数",
              goal > 0 and month_answered >= goal, month_answered, max(goal, 1)),
    ]

    # 报告：本周 / 本月
    monday = today - timedelta(days=today.weekday())
    week_start_dt = datetime(monday.year, monday.month, monday.day)
    month_start_dt = datetime(month_start.year, month_start.month, month_start.day)
    end_dt = datetime(today.year, today.month, today.day, 23, 59, 59)
    week = _range_stats(db, monday, today)
    week["focus_minutes"] = _focus_minutes(db, week_start_dt, end_dt)
    month = month_stats
    month["focus_minutes"] = _focus_minutes(db, month_start_dt, end_dt)

    return {
        "streak": streak,
        "longest_streak": longest,
        "total_submissions": total_subs,
        "correct": correct,
        "wrong_book": wrong_book,
        "focus_minutes_total": focus_min,
        "badges": badges,
        "badges_unlocked": sum(1 for b in badges if b["unlocked"]),
        "badges_total": len(badges),
        "report": {"week": week, "month": month},
        "goal": {"month": cur_month, "target": goal, "current": month_answered,
                 "percent": round(month_answered / goal * 100, 1) if goal else 0.0},
    }


@app.get("/api/growth/goal", summary="本月目标题数")
def get_growth_goal(db: Session = Depends(get_db)):
    cur_month = date.today().strftime("%Y-%m")
    g = db.query(models.GrowthGoal).filter(models.GrowthGoal.month == cur_month).first()
    return {"month": cur_month, "target": g.target if g else 100}


@app.put("/api/growth/goal", summary="设置本月目标题数")
def set_growth_goal(payload: GrowthGoalSet, db: Session = Depends(get_db)):
    cur_month = date.today().strftime("%Y-%m")
    target = max(int(payload.target), 1)
    g = db.query(models.GrowthGoal).filter(models.GrowthGoal.month == cur_month).first()
    if g:
        g.target = target
    else:
        g = models.GrowthGoal(month=cur_month, target=target)
        db.add(g)
    db.commit()
    return {"month": cur_month, "target": target}


# ----------------------------- 静态文件 & 前端 -----------------------------
ADMIN_HTML = os.path.join(FRONTEND_DIR, "admin", "index.html")
if os.path.isfile(ADMIN_HTML):
    @app.get("/admin", include_in_schema=False)
    @app.get("/admin/", include_in_schema=False)
    def admin_page():
        return FileResponse(ADMIN_HTML)


# 技术文章摘抄（lianglianglee 静态站）单服务融合：挂载在 /articles/，配合上面的路径重写中间件。
# 必须注册在 "/" 兜底挂载之前，否则会被 SPA 的 "/" 挂载抢走。
# 注意：StaticFiles 不会把 /articles 自动重定向到 /articles/，故显式补 307，避免前端 iframe(src=/articles) 404。
@app.get("/api/articles/status", summary="技术文章资源状态")
def articles_status():
    """供前端决定是否显示文章 iframe；资源不是镜像/仓库的必需内容。"""
    return {
        "available": ARTICLES_AVAILABLE,
        "message": "" if ARTICLES_AVAILABLE else ARTICLES_UNAVAILABLE_MESSAGE,
    }


@app.get("/articles", include_in_schema=False)
def _articles_root():
    if not ARTICLES_AVAILABLE:
        raise HTTPException(status_code=404, detail=ARTICLES_UNAVAILABLE_MESSAGE)
    return RedirectResponse(url="/articles/", status_code=307)

if ARTICLES_AVAILABLE:
    app.mount(ARTICLES_PREFIX, StaticFiles(directory=ARTICLES_BOOK_DIR, html=True), name="articles")
else:
    @app.get("/articles/{article_path:path}", include_in_schema=False)
    def _articles_unavailable(article_path: str):
        raise HTTPException(status_code=404, detail=ARTICLES_UNAVAILABLE_MESSAGE)

# 番茄待办 API（待办清单 + 番茄钟 + 专注统计）；必须注册在 "/" 兜底挂载之前。
# ----------------------------- 番茄待办：分类 / 完成记录 / 专注统计 -----------------------------
class PomodoroCompleteIn(BaseModel):
    todo_id: Optional[int] = None
    kind: str = Field(default="focus", pattern="^(focus|break)$")
    minutes: int = Field(default=25, ge=1, le=1440)
    completed: bool = True


@app.get("/api/todo/categories", summary="待办分类列表（含计数）")
def todo_categories(db: Session = Depends(get_db)):
    rows = (
        db.query(models.Todo.category, func.count(models.Todo.id))
        .filter(models.Todo.deleted == False, models.Todo.category != None, models.Todo.category != "")
        .group_by(models.Todo.category)
        .order_by(func.count(models.Todo.id).desc())
        .all()
    )
    return [{"name": c, "count": n} for c, n in rows]


@app.post("/api/pomodoro/complete", summary="记录一个完成的番茄 / 休息")
def pomodoro_complete(p: PomodoroCompleteIn, db: Session = Depends(get_db)):
    # 用本地时间（与 growth_summary 的本地日期边界一致），修复跨时区统计偏差
    now = datetime.now()
    mins = max(0, int(p.minutes))
    fs = models.FocusSession(
        todo_id=p.todo_id,
        kind=p.kind,
        minutes=mins,
        started_at=now - timedelta(minutes=mins),
        ended_at=now,
        actual_minutes=mins,
        completed=bool(p.completed),
    )
    db.add(fs)
    db.commit()
    db.refresh(fs)
    return {"id": fs.id, "kind": fs.kind, "minutes": fs.actual_minutes, "completed": fs.completed}


def _day_minutes_map(db, start_dt, end_dt):
    """区间内已完成专注按「本地日期」聚合为 {YYYY-MM-DD: 分钟数}（DB 无关，便于跨库）。"""
    rows = completed_focus(db, start_dt, end_dt).all()
    m = {}
    for row in rows:
        st, mins = local_started_at(row), row.actual_minutes
        if not st:
            continue
        key = st.date().isoformat()
        m[key] = m.get(key, 0) + int(mins or 0)
    return m


@app.get("/api/pomodoro/stats", summary="专注统计：今日/周/月分钟 + 今日番茄数 + 热力图 + 周纵览")
def pomodoro_stats(db: Session = Depends(get_db)):
    today = date.today()
    now = datetime.now()

    today_start = datetime(today.year, today.month, today.day)
    today_minutes = _focus_minutes(db, today_start, now)
    today_count = completed_focus(db, today_start, now).count()

    monday = today - timedelta(days=today.weekday())
    week_start = datetime(monday.year, monday.month, monday.day)
    week_minutes = _focus_minutes(db, week_start, now)

    month_start = datetime(today.year, today.month, 1)
    month_minutes = _focus_minutes(db, month_start, now)

    # 热力图：17 周 × 7 天，列优先（周→天），最右列为本周
    start_monday = monday - timedelta(weeks=16)
    day_map = _day_minutes_map(
        db, datetime(start_monday.year, start_monday.month, start_monday.day), now
    )
    heatmap = []
    for i in range(17 * 7):
        d = start_monday + timedelta(days=i)
        heatmap.append({"day": d.isoformat(), "minutes": day_map.get(d.isoformat(), 0)})

    # 本周纵览（周一~周日）
    week_overview = []
    for i in range(7):
        d = monday + timedelta(days=i)
        week_overview.append({"minutes": day_map.get(d.isoformat(), 0)})

    return {
        "today": {"minutes": today_minutes, "count": today_count},
        "week": {"minutes": week_minutes},
        "month": {"minutes": month_minutes},
        "heatmap": heatmap,
        "week_overview": week_overview,
    }


app.include_router(todo_router)

app.include_router(notes_router)

# 静态资源：按需暴露子目录，严禁把整个 data/ 挂成静态文件（否则 SQLite 库、WAL、备份可被 HTTP 下载）。
#   - 上传图片：/data/images/<file>
#   - 错题本导出 PDF：/data/wrong_book_export.pdf（显式路由，不暴露其它文件）
IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")
# 启动时保证目录和路由都存在：首次上传前访问图片 URL 不应因为 mount 缺失而被
# SPA 根路由吞掉。只暴露这一子目录，绝不暴露整个 data/。
app.mount("/data/images", StaticFiles(directory=IMAGES_DIR, check_dir=False), name="images")

@app.get("/data/wrong_book_export.pdf", include_in_schema=False)
def wrong_book_pdf():
    pdf_path = os.path.join(BASE_DIR, "data", "wrong_book_export.pdf")
    if not os.path.isfile(pdf_path):
        raise HTTPException(status_code=404, detail="尚未生成错题本导出")
    return FileResponse(pdf_path, filename="wrong_book_export.pdf", headers={"Cache-Control": "no-store"})

if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="static")
