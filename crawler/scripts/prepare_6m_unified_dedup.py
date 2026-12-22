#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unify Round 1 (3m + Vision Audits A/B) and Round 2 (6m 10 batches + Vision Audit R2_12),
apply exact vision OCR corrections, run high-confidence literal pre-merge, and split into
7 focused per-category files for fast 7-way parallel semantic deduplication.
"""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sqlite3

HERE = Path(__file__).resolve().parent
CRAWLER_DIR = HERE.parent
REPO_ROOT = CRAWLER_DIR.parent
R1_DIR = CRAWLER_DIR / "data" / "tmp" / "xiaohongshu-ai-infra-inference"
R2_DIR = CRAWLER_DIR / "data" / "tmp" / "xiaohongshu-ai-infra-6m-full"
UNIFIED_DIR = CRAWLER_DIR / "data" / "tmp" / "xiaohongshu-ai-infra-6m-unified"
CHUNKS_DIR = UNIFIED_DIR / "chunks"

CATEGORIES = [
    ("cat_1_engine", "推理引擎与框架"),
    ("cat_2_kvcache", "KV Cache 与显存优化"),
    ("cat_3_dist", "分布式并行与通信"),
    ("cat_4_cuda", "算子、CUDA 与性能调优"),
    ("cat_5_sys", "AI 平台、集群调度与系统设计"),
    ("cat_6_code", "手撕与工程编程"),
    ("cat_7_cs", "计算机基础与后端"),
]
CAT_SLUGS = {cat: slug for slug, cat in CATEGORIES}


def norm(s):
    return re.sub(r"[\s\W]+", "", (s or "").lower())


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]


def normalize_item(it, origin):
    urls = list(it.get("source_urls") or [])
    if it.get("source_url") and it["source_url"] not in urls:
        urls.append(it["source_url"])
    titles = list(it.get("source_titles") or [])
    if it.get("source_title") and it["source_title"] not in titles:
        titles.append(it["source_title"])
    companies = []
    for c in (it.get("companies") or []):
        c = str(c).strip()
        if c and c != "未知" and c not in companies:
            companies.append(c)
    comp = (it.get("company") or "").strip()
    if comp and comp != "未知" and comp not in companies:
        companies.append(comp)
    # Normalize common company aliases
    alias = {"阿里巴巴": "阿里", "阿里云": "阿里", "小鹏": "小鹏汽车", "ByteDance": "字节跳动", "NVIDIA": "英伟达"}
    companies = list(dict.fromkeys(alias.get(c, c) for c in companies))
    dt = (it.get("latest_date") or it.get("date") or "").strip()
    tags = [str(t).strip() for t in (it.get("tags") or []) if str(t).strip()]
    cat = (it.get("category") or "推理引擎与框架").strip()
    if cat not in CAT_SLUGS:
        cat = "推理引擎与框架"
    return {
        "question": (it.get("question") or "").strip(),
        "category": cat,
        "tags": list(dict.fromkeys(tags)),
        "companies": companies,
        "latest_date": dt,
        "source_urls": list(dict.fromkeys(urls)),
        "source_titles": list(dict.fromkeys(titles)),
        "origin": origin,
    }


def apply_corrections(items, audit_files):
    applied = 0
    for af in audit_files:
        if not af.exists():
            continue
        data = json.loads(af.read_text(encoding="utf-8"))
        for cor in data.get("corrections", []):
            old_q = (cor.get("old_question") or "").strip()
            new_q = (cor.get("corrected_question") or "").strip()
            if not old_q or not new_q:
                continue
            n_old = norm(old_q)
            for it in items:
                if it["question"] == old_q or norm(it["question"]) == n_old:
                    it["question"] = new_q
                    applied += 1
                    break
    return applied


def main():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    all_items = []

    # 1. Round 1 (already vision-clean base: final_new_questions.jsonl + vision_audit_A/B missed)
    r1_base = load_jsonl(R1_DIR / "final_new_questions.jsonl")
    for it in r1_base:
        all_items.append(normalize_item(it, "R1_3m"))

    r1_audits = [R1_DIR / "chunks" / "vision_audit_A.json", R1_DIR / "chunks" / "vision_audit_B.json"]
    r1_missed = 0
    for af in r1_audits:
        if af.exists():
            data = json.loads(af.read_text(encoding="utf-8"))
            for mq in data.get("missed_questions", []):
                all_items.append(normalize_item(mq, "R1_vision"))
                r1_missed += 1

    # 2. Round 2 (extracted_1..10, 7a, 7b, recovered + vision_audit_R2_12 missed)
    r2_chunks = sorted((R2_DIR / "chunks").glob("extracted_*.jsonl"))
    r2_raw = 0
    for cf in r2_chunks:
        for it in load_jsonl(cf):
            all_items.append(normalize_item(it, f"R2_{cf.stem}"))
            r2_raw += 1

    r2_audit = R2_DIR / "chunks" / "vision_audit_R2_12.json"
    r2_missed = 0
    if r2_audit.exists():
        data = json.loads(r2_audit.read_text(encoding="utf-8"))
        for mq in data.get("missed_questions", []):
            all_items.append(normalize_item(mq, "R2_vision"))
            r2_missed += 1

    cor_applied = apply_corrections(all_items, [*r1_audits, r2_audit])
    print(f"[load] R1_base={len(r1_base)} R1_vision_missed={r1_missed} R2_chunks({len(r2_chunks)})={r2_raw} R2_vision_missed={r2_missed} total={len(all_items)} corrections_applied={cor_applied}")

    # 3. High-confidence literal pre-merge (>=0.78) within each category to cut obvious duplicates fast
    by_cat = defaultdict(list)
    for it in all_items:
        by_cat[it["category"]].append(it)

    premerged_total = 0
    for slug, cat in CATEGORIES:
        bucket = by_cat[cat]
        merged = []
        merged_norms = []
        for it in bucket:
            nq = norm(it["question"])
            if len(nq) < 4:
                continue
            hit = None
            for idx, mn in enumerate(merged_norms):
                if nq == mn or SequenceMatcher(None, nq, mn).ratio() >= 0.78:
                    hit = idx
                    break
            if hit is not None:
                ex = merged[hit]
                for u in it["source_urls"]:
                    if u not in ex["source_urls"]:
                        ex["source_urls"].append(u)
                for t in it["source_titles"]:
                    if t not in ex["source_titles"]:
                        ex["source_titles"].append(t)
                for c in it["companies"]:
                    if c not in ex["companies"]:
                        ex["companies"].append(c)
                for tg in it["tags"]:
                    if tg not in ex["tags"]:
                        ex["tags"].append(tg)
                if it["latest_date"] > ex["latest_date"]:
                    ex["latest_date"] = it["latest_date"]
                if len(ex["question"]) < 16 and len(it["question"]) > len(ex["question"]):
                    ex["question"] = it["question"]
            else:
                merged.append(it)
                merged_norms.append(nq)
        out_p = CHUNKS_DIR / f"{slug}.json"
        out_p.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        premerged_total += len(merged)
        print(f"  {slug} ({cat}): {len(bucket)} -> {len(merged)} items ({out_p.stat().st_size} bytes)")

    # 4. Build comprehensive relevant DB reference (all AI/Infra/CUDA/OS/Net/Algo/CS titles in interview_memory.db)
    conn = sqlite3.connect(str(REPO_ROOT / "data" / "interview_memory.db"))
    rows = conn.execute("SELECT id, category, question_text FROM questions").fetchall()
    conn.close()
    pat = re.compile(
        r"vllm|sglang|kv|cache|paged|radix|flash|attention|prefill|decode|batch|quant|量化|推理|cuda|triton|nccl|"
        r"gpu|tensor|并行|allreduce|moe|lora|lru|链表|线程池|mysql|redis|kafka|etcd|k8s|pod|containerd|spring|rpc|"
        r"tcp|死锁|内存|softmax|matmul|gemm|投机|speculative|serving|router|网关|限流|降级|可观测|profile|"
        r"pytorch|ddp|fsdp|zero|checkpoint|gradient|norm|rope|transformer|编译|tvm|mlir|c\+\+|协程|进程|线程|锁|虚函数|智能指针|epoll|io|linux",
        re.I,
    )
    db_rel = [{"id": r[0], "cat": r[1], "q": r[2]} for r in rows if pat.search(r[2] or "")]
    (CHUNKS_DIR / "db_relevant_6m.json").write_text(json.dumps(db_rel, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ready] premerged_total={premerged_total}, db_relevant_6m={len(db_rel)}")


if __name__ == "__main__":
    main()
