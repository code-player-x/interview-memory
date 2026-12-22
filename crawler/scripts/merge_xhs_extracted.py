#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge LLM-extracted Xiaohongshu question batches, deduplicate internally and against
all project baselines (interview_memory.db, questions_v2/authored, questions-bank.json,
and optional historical AI Infra reviewed sets), and generate a clean Markdown report.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sqlite3

HERE = Path(__file__).resolve().parent
CRAWLER_DIR = HERE.parent
REPO_ROOT = CRAWLER_DIR.parent

CATEGORY_ORDER = [
    "推理引擎与框架",
    "KV Cache 与显存优化",
    "分布式并行与通信",
    "算子、CUDA 与性能调优",
    "AI 平台、集群调度与系统设计",
    "手撕与工程编程",
    "计算机基础与后端",
]


def norm(s):
    return re.sub(r"[\s\W]+", "", (s or "").lower())


def token_set(s):
    # Extract English tech terms + Chinese 2-grams for fast recall / similarity boost
    low = (s or "").lower()
    en = set(re.findall(r"[a-z][a-z0-9_+-]{1,}", low))
    zh = re.sub(r"[^\u4e00-\u9fff]+", "", low)
    bigrams = {zh[i:i+2] for i in range(max(0, len(zh) - 1))}
    return en | bigrams


def sim_score(q_norm, q_toks, ref_norm, ref_toks):
    if q_norm == ref_norm:
        return 1.0
    seq = SequenceMatcher(None, q_norm, ref_norm).ratio()
    if q_toks and ref_toks:
        inter = len(q_toks & ref_toks)
        jacc = inter / max(1, len(q_toks | ref_toks))
        return max(seq, jacc * 0.95)
    return seq


def load_baselines(extra_paths=None):
    """Return list of (source_label, title, norm_title, tokens)."""
    entries = []
    seen_norm = {}

    def add(label, title):
        t = (title or "").strip()
        nt = norm(t)
        if len(nt) < 4:
            return
        if nt in seen_norm:
            if label not in seen_norm[nt][0]:
                seen_norm[nt][0] = f"{seen_norm[nt][0]}+{label}"
            return
        row = [label, t, nt, token_set(t)]
        seen_norm[nt] = row
        entries.append(row)

    # 1. Active SQLite DB
    db_path = REPO_ROOT / "data" / "interview_memory.db"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            for (qtext,) in conn.execute("SELECT question_text FROM questions WHERE question_text IS NOT NULL"):
                add("db", qtext)
        finally:
            conn.close()

    # 2. Audited questions_v2/authored
    authored_dir = CRAWLER_DIR / "questions_v2" / "authored"
    if authored_dir.exists():
        for p in sorted(authored_dir.glob("*.jsonl")):
            if p.name.startswith("_"):
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                add("authored", obj.get("title") or obj.get("question"))

    # 3. Local questions-bank.json
    bank_path = CRAWLER_DIR / "data" / "questions-bank.json"
    if bank_path.exists():
        data = json.loads(bank_path.read_text(encoding="utf-8"))
        for it in data.get("items", []):
            add("bank", it.get("content") or it.get("question"))

    # 4. Extra baselines (e.g. Nov 2026 AI Infra reviewed 496)
    for raw in (extra_paths or []):
        p = Path(raw)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if not p.exists():
            continue
        label = p.stem[:24]
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            add(label, obj.get("title") or obj.get("question") or obj.get("content"))

    return entries


def find_best_match(q_norm, q_toks, baselines, min_thresh=0.68):
    best_score = 0.0
    best_row = None
    for row in baselines:
        rn = row[2]
        if q_norm == rn:
            return 1.0, row
        # Cheap upper bound on length ratio for SequenceMatcher
        len_max = max(len(q_norm), len(rn))
        len_min = min(len(q_norm), len(rn))
        if len_max == 0:
            continue
        if (2.0 * len_min / (len_max + len_min)) < min_thresh:
            if not (q_toks and row[3] and (len(q_toks & row[3]) / max(1, len(q_toks | row[3]))) >= min_thresh):
                continue
        sc = sim_score(q_norm, q_toks, rn, row[3])
        if sc > best_score:
            best_score = sc
            best_row = row
            if sc >= 0.98:
                break
    return best_score, best_row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--dup-thresh", type=float, default=0.72, help="与已有题库判重阈值（默认 0.72）")
    ap.add_argument("--internal-thresh", type=float, default=0.74, help="批内合并去重阈值（默认 0.74）")
    ap.add_argument("--extra-baseline", action="append", default=[])
    args = ap.parse_args(argv)

    out_dir = Path(args.dir).resolve()
    chunk_files = sorted((out_dir / "chunks").glob("extracted_*.jsonl"))
    raw_items = []
    for cf in chunk_files:
        for line in cf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw_items.append(json.loads(line))
            except Exception as e:
                print(f"[warn] bad json line in {cf.name}: {e}")

    print(f"[merge] chunk_files={len(chunk_files)} raw_extracted={len(raw_items)}", flush=True)

    # Step 1: Internal dedup across batches, preserving all companies/dates/urls/tags
    merged = []
    merged_meta = []
    for it in raw_items:
        q = (it.get("question") or "").strip()
        nq = norm(q)
        if len(nq) < 4:
            continue
        tq = token_set(q)
        hit_idx = None
        for idx, (mn, mt) in enumerate(merged_meta):
            if sim_score(nq, tq, mn, mt) >= args.internal_thresh:
                hit_idx = idx
                break
        comp = (it.get("company") or "未知").strip() or "未知"
        dt = (it.get("date") or "").strip()
        url = (it.get("source_url") or "").strip()
        title = (it.get("source_title") or "").strip()
        tags = [str(t).strip() for t in (it.get("tags") or []) if str(t).strip()]
        cat = (it.get("category") or "推理引擎与框架").strip()
        if hit_idx is not None:
            ex = merged[hit_idx]
            if url and url not in ex["source_urls"]:
                ex["source_urls"].append(url)
                ex["source_titles"].append(title)
            if comp != "未知" and comp not in ex["companies"]:
                ex["companies"].append(comp)
            if dt and dt > ex["latest_date"]:
                ex["latest_date"] = dt
            for tg in tags:
                if tg not in ex["tags"]:
                    ex["tags"].append(tg)
            ex["mention_count"] = len(ex["source_urls"]) or (ex["mention_count"] + 1)
            # Prefer slightly more descriptive phrasing if existing is very short
            if len(ex["question"]) < 14 and len(q) > len(ex["question"]) and len(q) <= 65:
                ex["question"] = q
        else:
            merged.append({
                "question": q,
                "category": cat,
                "tags": list(dict.fromkeys(tags)),
                "companies": [] if comp == "未知" else [comp],
                "latest_date": dt,
                "source_urls": [url] if url else [],
                "source_titles": [title] if title else [],
                "mention_count": 1,
            })
            merged_meta.append((nq, tq))

    print(f"[merge] after internal dedup: {len(merged)} unique questions", flush=True)

    # Step 2: Dedup against active project baselines (DB + authored + bank)
    core_baselines = load_baselines(extra_paths=[])
    extra_baselines = load_baselines(extra_paths=args.extra_baseline) if args.extra_baseline else []
    extra_only = []
    if args.extra_baseline:
        for raw in args.extra_baseline:
            p = Path(raw)
            if not p.is_absolute():
                p = (REPO_ROOT / p).resolve()
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    t = (obj.get("title") or obj.get("question") or obj.get("content") or "").strip()
                    nt = norm(t)
                    if len(nt) >= 4:
                        extra_only.append([p.stem, t, nt, token_set(t)])

    print(f"[baseline] core(db+authored+bank)={len(core_baselines)} extra_ai_infra={len(extra_only)}", flush=True)

    new_vs_core = []
    dup_vs_core = []
    for item, (nq, tq) in zip(merged, merged_meta):
        sc, hit = find_best_match(nq, tq, core_baselines, min_thresh=args.dup_thresh)
        ex_sc, ex_hit = find_best_match(nq, tq, extra_only, min_thresh=args.dup_thresh) if extra_only else (0.0, None)
        item["in_nov_ai_infra_draft"] = bool(ex_hit and ex_sc >= args.dup_thresh)
        if ex_hit and ex_sc >= args.dup_thresh:
            item["nov_ai_infra_match"] = {"score": round(ex_sc, 3), "title": ex_hit[1]}
        if hit and sc >= args.dup_thresh:
            item["matched_baseline"] = {"source": hit[0], "score": round(sc, 3), "title": hit[1]}
            dup_vs_core.append(item)
        else:
            new_vs_core.append(item)

    # Sort by mention_count desc, then latest_date desc
    def sort_key(x):
        return (-x["mention_count"], -(1 if not x["in_nov_ai_infra_draft"] else 0), x["latest_date"] or "")

    new_vs_core.sort(key=lambda x: (-x["mention_count"], x["in_nov_ai_infra_draft"], -(int(x["latest_date"].replace("-", "")) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", x["latest_date"] or "") else 0)))
    dup_vs_core.sort(key=lambda x: -x["mention_count"])

    (out_dir / "extracted_all.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in merged) + "\n", encoding="utf-8"
    )
    (out_dir / "new_questions.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in new_vs_core) + "\n", encoding="utf-8"
    )
    (out_dir / "duplicate_matches.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dup_vs_core) + "\n", encoding="utf-8"
    )

    # Generate Markdown report
    by_cat = defaultdict(list)
    for x in new_vs_core:
        by_cat[x["category"]].append(x)

    brand_new_count = sum(1 for x in new_vs_core if not x["in_nov_ai_infra_draft"])
    today_str = datetime.now().strftime("%Y-%m-%d")
    md_path = out_dir / f"AI-Infra-小红书面经新题清单-{today_str}.md"

    lines = [
        f"# 小红书 AI Infra / vLLM / SGLang 近三月面经新题清单（{today_str}）",
        "",
        "## 采集与去重概览",
        f"- **原始帖子**：70 篇（近 90 天：`2026-09-22` ~ `2026-12-21`，含 38 篇图文帖 167 张配图 OCR）",
        f"- **LLM 抽取原始题数**：{len(raw_items)} 道 → 批内去重合并后 **{len(merged)} 道**",
        f"- **与现有主库去重**（`interview_memory.db` + `questions_v2/authored` + `questions-bank.json`，共 {len(core_baselines)} 题，阈值 {args.dup_thresh}）：",
        f"  - 命中已有主库（跳过）：**{len(dup_vs_core)} 道**",
        f"  - **主库未收录新题：{len(new_vs_core)} 道**（其中未出现在 11 月 AI Infra 草稿 496 题中的全新题：**{brand_new_count} 道**）",
        "",
        "### 分类分布（主库新题）",
        "| 分类 | 新题数 | 高频题（≥2 篇面经提及） |",
        "| --- | ---: | ---: |",
    ]
    cats = [c for c in CATEGORY_ORDER if c in by_cat] + [c for c in by_cat if c not in CATEGORY_ORDER]
    for c in cats:
        items = by_cat[c]
        hi = sum(1 for x in items if x["mention_count"] >= 2)
        lines.append(f"| {c} | {len(items)} | {hi} |")
    lines.append("")

    # High-frequency spotlight
    hot = [x for x in new_vs_core if x["mention_count"] >= 2]
    if hot:
        lines.append("## 高频必看新题（多篇小红书面经重复出现）")
        lines.append("")
        for idx, x in enumerate(hot, 1):
            comps = " / ".join(x["companies"]) if x["companies"] else "未注明公司"
            tags = ", ".join(x["tags"][:5])
            src_links = " ".join(f"[原帖{i}]({u})" for i, u in enumerate(x["source_urls"][:3], 1))
            lines.append(f"{idx}. **[{x['category']}] {x['question']}**  ")
            lines.append(f"   - 提及：{x['mention_count']} 篇 ｜ 公司：{comps} ｜ 最新：{x['latest_date']} ｜ 标签：`{tags}` ｜ {src_links}")
        lines.append("")

    # Full list by category
    lines.append("## 完整新题清单（按分类）")
    lines.append("")
    for c in cats:
        items = by_cat[c]
        lines.append(f"### {c}（{len(items)} 题）")
        lines.append("")
        for idx, x in enumerate(items, 1):
            comps = " / ".join(x["companies"]) if x["companies"] else ""
            meta = []
            if x["mention_count"] > 1:
                meta.append(f"🔥{x['mention_count']}次")
            if comps:
                meta.append(comps)
            if x["latest_date"]:
                meta.append(x["latest_date"])
            if x["tags"]:
                meta.append("`" + ", ".join(x["tags"][:4]) + "`")
            src = f"[原帖]({x['source_urls'][0]})" if x["source_urls"] else ""
            if src:
                meta.append(src)
            lines.append(f"{idx}. **{x['question']}** — " + " ｜ ".join(meta))
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] new_vs_core={len(new_vs_core)} (brand_new={brand_new_count}) dup_vs_core={len(dup_vs_core)}")
    print(f"[cat] {dict(Counter(x['category'] for x in new_vs_core))}")
    print(f"[md] {md_path}")


if __name__ == "__main__":
    main()
