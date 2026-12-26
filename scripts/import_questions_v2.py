#!/usr/bin/env python3
"""将已审核的 questions_v2 JSONL 题库安全导入应用数据库。

默认读取 crawler/questions_v2/authored/：该目录是 curate_full_v2.py 的最终来源，
与 full_v2/ 中渲染出的当前题库一一对应。默认按题面去重，可重复执行；
--replace 只替换 platform=questions_v2 的题，并在发现学习记录关联时拒绝执行。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "crawler" / "questions_v2" / "authored"
CURATED_QUESTION_COUNT = 3494
# 固定 64 位整数咨询锁键（小于 signed int64 上限），用于在 PostgreSQL 上按来源串行化
# questions_v2 导入/替换，避免空表时 FOR UPDATE 无行可锁导致双份重复导入。
PG_IMPORT_V2_LOCK_KEY = 0x515632494D504F52
MYSQL_IMPORT_V2_LOCK_NAME = "interview_memory_import_questions_v2"

DOMAIN_LABELS = {
    "cpp": "C++",
    "ai-platform": "AI 平台与集群调度",
    "ai-kvcache": "KV Cache 与显存优化",
    "ai-inference": "推理引擎与框架",
    "ai-distributed": "分布式训练与集合通信",
    "ai-cuda": "算子、CUDA 与编译优化",
    "ai-coding": "AI Infra 手撕与编程",
    "agent": "Agent 架构与工程",
    "ai-product": "AI 产品与应用",
    "algorithm": "算法与数据结构",
    "behavioral": "行为与项目面试",
    "design-pattern": "设计模式",
    "distributed": "分布式系统",
    "engineering": "工程化与 DevOps",
    "evaluation": "评估与可观测",
    "frontend": "前端工程",
    "general": "通用技术与职业问题",
    "go": "Go",
    "java": "Java",
    "llm-basics": "大模型与 AI 基础概念",
    "llm-posttraining": "大模型后训练（微调/对齐）",
    "llm-pretraining": "大模型预训练",
    "mq": "消息队列",
    "multimodal": "多模态",
    "mongodb": "MongoDB",
    "mysql": "MySQL",
    "os-network": "操作系统与网络",
    "prompt": "提示工程",
    "puzzle": "智力与开放题",
    "rag": "RAG 与向量检索",
    "redis": "Redis",
    "safety": "安全与沙箱",
    "system-design": "系统设计",
}


def source_rows(files):
    for file in files:
        for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"无效 JSONL：{file}:{number}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"题目须为 JSON 对象：{file}:{number}")
            yield file, number, item


def load_questions(source: Path, *, with_source_id: bool = False, allow_idless_batch: bool = False) -> Iterable[dict]:
    """默认校验完整审核题库；旧格式的无 ID 批次仅用于自定义增量导入。"""
    if not source.is_dir():
        raise FileNotFoundError(f"题库目录不存在: {source}")
    files = sorted(p for p in source.glob("*.jsonl") if not p.name.startswith("_"))
    if not files:
        raise ValueError(f"题库目录中没有 JSONL 文件: {source}")
    rows = list(source_rows(files))
    legacy = (allow_idless_batch and not with_source_id and source.resolve() != DEFAULT_SOURCE.resolve()
              and all("id" not in item for _, _, item in rows))
    expected_files = {f"{domain}.jsonl" for domain in DOMAIN_LABELS}
    actual_files = {file.name for file in files}
    if not legacy and actual_files != expected_files:
        raise ValueError(
            f"题库分类文件不完整或含未知分类: 缺少 {sorted(expected_files - actual_files)}，"
            f"多出 {sorted(actual_files - expected_files)}"
        )
    questions = []
    seen_ids = set()
    seen_titles = set()
    for file, number, item in rows:
        domain = file.stem
        category = DOMAIN_LABELS.get(domain, domain)
        title = str(item.get("title") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not title or not answer:
            raise ValueError(f"题目或答案为空：{file}:{number}")
        qid = str(item.get("id") or "").strip()
        if not legacy and (not qid or qid in seen_ids):
            raise ValueError(f"题目 ID 为空或重复：{file}:{number} ({qid})")
        if not legacy and title in seen_titles:
            raise ValueError(f"题面重复：{file}:{number} ({title})")
        seen_ids.add(qid)
        seen_titles.add(title)
        freq = item.get("freq")
        tags = [category]
        if isinstance(freq, int) and freq >= 4:
            tags.append("高频")
        question = {
            "platform": "questions_v2",
            "category": category,
            "tags": ",".join(tags),
            # 原始数据并不定义难度；固定中等，避免把“出现频率”误作难度。
            "difficulty": 2,
            "question_text": title,
            "reference_answer": answer,
            "keywords": str(item.get("kaodian") or "").strip(),
        }
        if with_source_id:
            question["source_id"] = qid
        questions.append(question)
    if not legacy and len(questions) != CURATED_QUESTION_COUNT:
        raise ValueError(
            f"题库数量不符：实际 {len(questions)}，预期 {CURATED_QUESTION_COUNT}；"
            "请核对审核题库后再更新预期数量"
        )
    yield from questions


def _acquire_v2_import_lock(
    db,
    *,
    Question,
    dialect_name: str | None = None,
):
    """在读取题库前按数据库方言获取导入互斥锁（空表同样生效）。

    - SQLite：0 行 UPDATE 即可立即将事务升级为 RESERVED 写锁，串行化所有并发写入；
    - PostgreSQL：使用事务级 pg_advisory_xact_lock，提交或回滚时自动释放；
    - MySQL：使用命名锁 GET_LOCK，并返回释放回调供 finally 清理。
    """
    from sqlalchemy import text

    dialect = dialect_name or db.get_bind().dialect.name
    if dialect == "sqlite":
        db.query(Question).filter(Question.platform == "questions_v2").update(
            {"id": Question.id}, synchronize_session=False
        )
        return None
    if dialect == "postgresql":
        db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": PG_IMPORT_V2_LOCK_KEY})
        return None
    if dialect == "mysql":
        acquired = db.execute(
            text("SELECT GET_LOCK(:name, 30)"), {"name": MYSQL_IMPORT_V2_LOCK_NAME}
        ).scalar()
        if acquired != 1:
            raise RuntimeError("无法获取 questions_v2 导入互斥锁，请稍后重试")

        def _release():
            db.execute(text("SELECT RELEASE_LOCK(:name)"), {"name": MYSQL_IMPORT_V2_LOCK_NAME})

        return _release
    return None


def _lock_and_check_existing_v2(
    db,
    *,
    Question,
    Submission,
    WrongBook,
    ReviewSchedule,
    QuestionNote,
    dialect_name: str | None = None,
) -> list[int]:
    """锁定待替换的 questions_v2 题目并校验不存在任何关联学习记录，返回待删除主键列表。"""
    dialect = dialect_name or db.get_bind().dialect.name
    query = db.query(Question.id).filter(Question.platform == "questions_v2").order_by(Question.id)
    if dialect != "sqlite":
        # PostgreSQL/MySQL 按主键顺序加行级排他锁，与笔记/作答等写路径的锁顺序一致。
        query = query.with_for_update()
    locked_ids = [row_id for (row_id,) in query.all()]
    if not locked_ids:
        return []

    from backend.models import QuestionMastery

    v2_ids = db.query(Question.id).filter(Question.platform == "questions_v2")
    dependent_count = sum((
        db.query(Submission).filter(Submission.question_id.in_(v2_ids)).count(),
        db.query(WrongBook).filter(WrongBook.question_id.in_(v2_ids)).count(),
        db.query(ReviewSchedule).filter(ReviewSchedule.question_id.in_(v2_ids)).count(),
        db.query(QuestionNote).filter(QuestionNote.question_id.in_(v2_ids)).count(),
        db.query(QuestionMastery).filter(QuestionMastery.question_id.in_(v2_ids)).count(),
    ))
    if dependent_count:
        raise ValueError(
            "拒绝替换 questions_v2：已有学习记录关联这些题目，请先完成迁移。"
        )
    return locked_ids


def _delete_question_ids(db, Question, question_ids: list[int]) -> None:
    """分批按已锁定的精确主键删除旧题目，规避跨库 IN 参数上限。"""
    for start in range(0, len(question_ids), 500):
        db.query(Question).filter(
            Question.id.in_(question_ids[start:start + 500])
        ).delete(synchronize_session=False)


def _replace_existing_v2(
    db,
    *,
    Question,
    Submission,
    WrongBook,
    ReviewSchedule,
    QuestionNote,
    dialect_name: str | None = None,
) -> list[int]:
    """兼容辅助函数：校验依赖并按已锁定主键删除旧 questions_v2 题目。"""
    locked_ids = _lock_and_check_existing_v2(
        db,
        Question=Question,
        Submission=Submission,
        WrongBook=WrongBook,
        ReviewSchedule=ReviewSchedule,
        QuestionNote=QuestionNote,
        dialect_name=dialect_name,
    )
    if locked_ids:
        _delete_question_ids(db, Question, locked_ids)
    return locked_ids


def import_questions(
    source: Path, dry_run: bool = False, replace: bool = False,
) -> tuple[int, int, int]:
    """导入题库，返回 (总数, 新增数, 去重跳过数)。

    ``replace`` 仅用于把已导入的 questions_v2 批次同步到审核后的源题库。
    为保护学习进度，任何关联的作答、错题、复习、笔记或斩题记录都会使替换失败；
    替换时先写入并 flush 新题再按原始 ID 删除旧题，防止 SQLite 复用被删题目的 ID 造成串题。
    """
    questions = list(load_questions(source, allow_idless_batch=not replace))
    total = len(questions)
    if replace and total == 0:
        raise ValueError("拒绝替换 questions_v2：源文件没有题目")
    if dry_run:
        return total, 0, 0

    # 同一批次也可能在多个分类文件中包含同题；按文件/行顺序保留首条。
    # 保留原始总数，使返回的跳过数包含批次内重复题。
    unique = {}
    for item in questions:
        unique.setdefault(item["question_text"], item)
    questions = list(unique.values())

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sqlalchemy import or_
    from backend.db import SessionLocal, init_db
    from backend.models import Question, QuestionNote, ReviewSchedule, Submission, WrongBook

    init_db()
    db = SessionLocal()
    release_lock = None
    try:
        release_lock = _acquire_v2_import_lock(db, Question=Question)
        old_v2_ids: list[int] = []
        if replace:
            old_v2_ids = _lock_and_check_existing_v2(
                db,
                Question=Question,
                Submission=Submission,
                WrongBook=WrongBook,
                ReviewSchedule=ReviewSchedule,
                QuestionNote=QuestionNote,
            )
            # 替换批次时仅对比其他来源已有题目；旧 v2 题目留到新题 flush 后再删，
            # 保证新题主键严格大于原最大 id（杜绝 SQLite 删除最大 id 后复用旧 id）。
            existing = {
                qtext
                for (qtext,) in (
                    db.query(Question.question_text)
                    .filter(or_(Question.platform.is_(None), Question.platform != "questions_v2"))
                    .all()
                )
            }
        else:
            existing = {qtext for (qtext,) in db.query(Question.question_text).all()}
        new_rows = [item for item in questions if item["question_text"] not in existing]
        if new_rows:
            db.add_all(Question(**item) for item in new_rows)
            db.flush()
        if old_v2_ids:
            _delete_question_ids(db, Question, old_v2_ids)
        db.commit()
        return total, len(new_rows), total - len(new_rows)
    except BaseException:
        db.rollback()
        raise
    finally:
        if release_lock is not None:
            try:
                release_lock()
            except Exception:
                pass
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="导入已审核的 questions_v2 题库")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="JSONL 题库目录")
    parser.add_argument("--dry-run", action="store_true", help="仅校验题库，不写入数据库")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="安全替换已导入的 questions_v2 批次；存在关联学习记录时拒绝执行",
    )
    args = parser.parse_args()
    total, imported, skipped = import_questions(args.source, args.dry_run, args.replace)
    if args.dry_run:
        print(f"校验通过：{total} 道题")
    else:
        print(f"导入完成：总计 {total}，新增 {imported}，已存在跳过 {skipped}")
        if skipped and not args.replace:
            print("注意：增量导入不会更新已有答案。同步本地 SQLite 请使用 scripts/sync_questions_v2.py，先预览再 --write。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
