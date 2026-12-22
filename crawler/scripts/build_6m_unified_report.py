#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble the ultimate 6-month unified Xiaohongshu AI Infra question bank & Markdown report
from the 7 per-category semantic dedup cluster files.
"""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

CRAWLER_DIR = Path(__file__).resolve().parent.parent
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


def load_posts_count(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]


def main():
    r1_posts = load_posts_count(R1_DIR / "posts.jsonl")
    r2_posts = load_posts_count(R2_DIR / "posts.jsonl")
    all_posts = {p["id"]: p for p in [*r1_posts, *r2_posts]}
    dates_all = sorted(p.get("date", "") for p in all_posts.values() if p.get("date"))
    months = Counter(d[:7] for d in dates_all)

    canonical_all = []
    input_total = 0
    for slug, cat_name in CATEGORIES:
        items = json.loads((CHUNKS_DIR / f"{slug}.json").read_text(encoding="utf-8"))
        clusters = json.loads((CHUNKS_DIR / f"clusters_{slug}.json").read_text(encoding="utf-8"))
        input_total += len(items)
        seen_idx = set()
        for cl in clusters:
            idxs = cl["member_indices"]
            for i in idxs:
                assert 0 <= i < len(items), f"Index {i} out of range in {slug}"
                assert i not in seen_idx, f"Duplicate index {i} in {slug}"
                seen_idx.add(i)
            urls, titles, companies, tags, dates, variants = [], [], [], [], [], []
            for i in idxs:
                m = items[i]
                q = m["question"]
                if q not in variants:
                    variants.append(q)
                for u in m.get("source_urls", []):
                    if u and u not in urls:
                        urls.append(u)
                for t in m.get("source_titles", []):
                    if t and t not in titles:
                        titles.append(t)
                for c in m.get("companies", []):
                    if c and c != "未知" and c not in companies:
                        companies.append(c)
                for tg in m.get("tags", []):
                    if tg and tg not in tags:
                        tags.append(tg)
                if m.get("latest_date"):
                    dates.append(m["latest_date"])
            canonical_all.append({
                "question": cl["canonical_question"].strip(),
                "category": cat_name,
                "post_count": len(urls),
                "merged_variants_count": len(idxs),
                "companies": companies,
                "latest_date": max(dates) if dates else "",
                "tags": tags[:8],
                "source_urls": urls,
                "source_titles": titles,
                "variants": variants,
                "db_match_id": cl.get("db_match_id"),
                "db_match_text": (cl.get("db_match_text") or "").strip(),
            })
        assert len(seen_idx) == len(items), f"Coverage mismatch in {slug}: {len(seen_idx)} vs {len(items)}"

    new_items = [x for x in canonical_all if x["db_match_id"] is None]
    db_dups = [x for x in canonical_all if x["db_match_id"] is not None]

    def date_int(s):
        return int(s.replace("-", "")) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s or "") else 0

    new_items.sort(key=lambda x: (-x["post_count"], -x["merged_variants_count"], -date_int(x["latest_date"])))
    db_dups.sort(key=lambda x: (-x["post_count"], -x["merged_variants_count"]))

    (UNIFIED_DIR / "final_6m_new_questions.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in new_items) + "\n", encoding="utf-8"
    )
    (UNIFIED_DIR / "final_6m_db_duplicates.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in db_dups) + "\n", encoding="utf-8"
    )
    # Also save unified 238 raw posts
    (UNIFIED_DIR / "posts_6m_all.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in all_posts.values()) + "\n", encoding="utf-8"
    )

    by_cat = defaultdict(list)
    for x in new_items:
        by_cat[x["category"]].append(x)

    hot3 = [x for x in new_items if x["post_count"] >= 3]
    hot2 = [x for x in new_items if x["post_count"] >= 2]
    comp_counter = Counter(c for x in new_items for c in x["companies"])
    top_comps = ", ".join(f"{k}({v})" for k, v in comp_counter.most_common(15))
    month_str = " ｜ ".join(f"{k}: {v}篇" for k, v in sorted(months.items()))

    today = datetime.now().strftime("%Y-%m-%d")
    md_path = UNIFIED_DIR / f"AI-Infra-小红书近六个月全量面经新题库-{today}.md"

    lines = [
        f"# 小红书 AI Infra 全方向近六个月面经新题库（视觉直读校验 + 语义去重版 · {today}）",
        "",
        "## 采集、视觉校验与去重总览",
        f"- **覆盖范围**：近 6 个月（`{dates_all[0]}` ~ `{dates_all[-1]}`），整合两轮配置（推理核心 8 词 + CUDA/Triton/NCCL/GPU 调度/算子/分布式训练全量 16 词）",
        f"- **原始帖子**：去重后共 **{len(all_posts)} 篇**（Round 1: {len(r1_posts)} 篇 + Round 2: {len(r2_posts)} 篇，全程零限流零验证码）",
        f"  - 按月分布：{month_str}",
        f"- **图文解析与视觉校验**：本地 Windows 中文 OCR 580 张配图 + 多模态视觉模型（`read_file` 原图）直读复核 **280+ 张高价值截图**，补回 58 道漏题并修正数十处术语/公式/指令乱码（如 `ldcs`/`__shfl_down_sync`/`TileLang`/`TMA`/`WGMMA`/`FlashInfer`/`Marlin`/`RoCE/IB`/`2(N-1)/N`/`Slurm`/`GRPO` 等），同时靠视觉剔除了模板水帖与模拟题",
        f"- **7 域语义去重与全库比对**（对照 `interview_memory.db` 2,531 题）：",
        f"  - 预合并输入 **{input_total} 条** → 语义归并收敛为 **{len(canonical_all)} 道**独立考点",
        f"  - 命中本地主库（已收录，自动跳过）：**{len(db_dups)} 道**",
        f"  - **最终净增新题：{len(new_items)} 道**（其中 ≥3 篇高频核心题 **{len(hot3)} 道**，≥2 篇高频题 **{len(hot2)} 道**）",
        f"- **覆盖大厂 Top 15**：{top_comps}",
        "",
        "### 净增新题分类分布",
        "| 分类 | 净增新题数 | ≥2 篇高频 | ≥3 篇超高频 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, cat_name in CATEGORIES:
        arr = by_cat[cat_name]
        h2 = sum(1 for x in arr if x["post_count"] >= 2)
        h3 = sum(1 for x in arr if x["post_count"] >= 3)
        lines.append(f"| {cat_name} | {len(arr)} | {h2} | {h3} |")
    lines.append("")

    if hot3:
        lines.append(f"## 🔥🔥 超高频必背核心题（≥3 篇小红书面经重复出现，共 {len(hot3)} 题）")
        lines.append("")
        for idx, x in enumerate(hot3, 1):
            comps = " / ".join(x["companies"][:6]) if x["companies"] else "多源合集"
            tags = ", ".join(x["tags"][:5])
            srcs = " ".join(f"[原帖{i}]({u})" for i, u in enumerate(x["source_urls"][:4], 1))
            lines.append(f"{idx}. **[{x['category']}] {x['question']}**  ")
            lines.append(f"   - 频次：**{x['post_count']} 篇提及**（合并 {x['merged_variants_count']} 条表述） ｜ 公司：{comps} ｜ 最新：{x['latest_date']} ｜ 标签：`{tags}` ｜ {srcs}")
        lines.append("")

    lines.append(f"## 完整净增新题清单（按 7 大技术域，共 {len(new_items)} 题）")
    lines.append("")
    for _, cat_name in CATEGORIES:
        arr = by_cat[cat_name]
        lines.append(f"### {cat_name}（{len(arr)} 题）")
        lines.append("")
        for idx, x in enumerate(arr, 1):
            meta = []
            if x["post_count"] >= 2:
                meta.append(f"🔥{x['post_count']}篇")
            if x["companies"]:
                meta.append(" / ".join(x["companies"][:5]))
            if x["latest_date"]:
                meta.append(x["latest_date"])
            if x["tags"]:
                meta.append("`" + ", ".join(x["tags"][:4]) + "`")
            if x["source_urls"]:
                meta.append(" ".join(
                    f"[原帖{i}]({u})" if len(x["source_urls"]) > 1 else f"[原帖]({u})"
                    for i, u in enumerate(x["source_urls"][:3], 1)
                ))
            lines.append(f"{idx}. **{x['question']}** — " + " ｜ ".join(meta))
        lines.append("")

    if db_dups:
        lines.append(f"## 附录：已命中本地主库而被去重的题目（共 {len(db_dups)} 题）")
        lines.append("")
        for idx, x in enumerate(db_dups, 1):
            lines.append(f"{idx}. {x['question']}（{x['post_count']}篇提及） → 命中 DB `#{x['db_match_id']}`：{x['db_match_text']}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[FINAL_6M] posts={len(all_posts)} canonical={len(canonical_all)} new={len(new_items)} hot3={len(hot3)} hot2={len(hot2)} db_dups={len(db_dups)}")
    print(f"[CATS] {dict((c, len(by_cat[c])) for _, c in CATEGORIES)}")
    print(f"[MD] {md_path}")


if __name__ == "__main__":
    main()
