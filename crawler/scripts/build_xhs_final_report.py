#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble final semantically deduplicated Xiaohongshu AI Infra new questions report."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "tmp" / "xiaohongshu-ai-infra-inference"
CHUNKS_DIR = OUT_DIR / "chunks"

GROUPS = [
    ("group_1_engine_kv.json", "clusters_1.json"),
    ("group_2_dist_cuda.json", "clusters_2.json"),
    ("group_3_sys_code_cs.json", "clusters_3.json"),
]

CATEGORY_ORDER = [
    "推理引擎与框架",
    "KV Cache 与显存优化",
    "分布式并行与通信",
    "算子、CUDA 与性能调优",
    "AI 平台、集群调度与系统设计",
    "手撕与工程编程",
    "计算机基础与后端",
]


def main():
    canonical_all = []
    for gfile, cfile in GROUPS:
        items = json.loads((CHUNKS_DIR / gfile).read_text(encoding="utf-8"))
        clusters = json.loads((CHUNKS_DIR / cfile).read_text(encoding="utf-8"))
        seen_idx = set()
        for cl in clusters:
            idxs = cl["member_indices"]
            for i in idxs:
                assert 0 <= i < len(items), f"Index {i} out of range for {gfile}"
                assert i not in seen_idx, f"Duplicate index {i} in {cfile}"
                seen_idx.add(i)
            urls = []
            titles = []
            companies = []
            tags = []
            dates = []
            variants = []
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
                "category": cl["category"].strip(),
                "mention_count": max(len(urls), len(idxs)),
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
        assert len(seen_idx) == len(items), f"Coverage mismatch in {cfile}: {len(seen_idx)} vs {len(items)}"

    # Include the 1 literal duplicate caught earlier in duplicate_matches.jsonl
    lit_dups = []
    lit_path = OUT_DIR / "duplicate_matches.jsonl"
    if lit_path.exists():
        lit_dups = [json.loads(l) for l in lit_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    new_items = [x for x in canonical_all if x["db_match_id"] is None]
    db_dups = [x for x in canonical_all if x["db_match_id"] is not None]

    def date_int(s):
        return int(s.replace("-", "")) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s or "") else 0

    new_items.sort(key=lambda x: (-x["post_count"], -x["merged_variants_count"], -date_int(x["latest_date"])))
    db_dups.sort(key=lambda x: (-x["post_count"], -x["merged_variants_count"]))

    (OUT_DIR / "final_new_questions.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in new_items) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "final_db_duplicates.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in db_dups) + "\n", encoding="utf-8"
    )

    by_cat = defaultdict(list)
    for x in new_items:
        by_cat[x["category"]].append(x)

    today = datetime.now().strftime("%Y-%m-%d")
    md_path = OUT_DIR / f"AI-Infra-小红书面经新题清单-{today}.md"

    total_posts = sum(1 for l in (OUT_DIR / "posts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    hot = [x for x in new_items if x["post_count"] >= 2]
    vllm_sglang = [
        x for x in new_items
        if re.search(r"vllm|sglang|pagedattention|radixattention|kv\s*cache|prefill|decode|continuous\s*batch|投机解码|speculative|mtp|prefix\s*cach|chunked|pd\s*分离",
                     x["question"] + " " + " ".join(x["tags"]), re.I)
    ]

    lines = [
        f"# 小红书 AI Infra / vLLM / SGLang 近三月面经新题清单（语义去重版 · {today}）",
        "",
        "## 采集与语义去重总览",
        f"- **检索配置**：`crawler/config/xiaohongshu-ai-infra-inference.json`（8 组推理核心词，窗口 `2026-09-22` ~ `2026-12-21`）",
        f"- **原始采集**：**{total_posts} 篇**（含 38 篇配图帖 167 张图片 Windows 中文 OCR，零限流零验证码）",
        f"- **有效面经**：**51 篇**（剔除 19 篇招聘/简历求改/吐槽/非 Infra 帖）→ LLM 深度抽取 **413 道**原始题",
        f"- **两阶段去重结果**（批内字面 + 跨帖语义聚类 + 对照 `interview_memory.db` 2,531 题与母库）：",
        f"  - 语义合并同考点重复题：**{399 - len(canonical_all) + 13} 处** → 收敛为 **{len(canonical_all)} 道**独立考点",
        f"  - 命中现有主库（已收录，自动跳过）：**{len(db_dups) + len(lit_dups)} 道**（语义命中 {len(db_dups)} + 字面命中 {len(lit_dups)}）",
        f"  - **最终净增新题：{len(new_items)} 道**（其中多篇高频题 **≥2 篇提及：{len(hot)} 道**，推理引擎/vLLM/SGLang/KV Cache 核心题 **{len(vllm_sglang)} 道**）",
        "",
        "### 净增新题分类分布",
        "| 分类 | 净增新题数 | 高频题（≥2 篇提及） |",
        "| --- | ---: | ---: |",
    ]
    cats = [c for c in CATEGORY_ORDER if c in by_cat] + [c for c in by_cat if c not in CATEGORY_ORDER]
    for c in cats:
        arr = by_cat[c]
        hi = sum(1 for x in arr if x["post_count"] >= 2)
        lines.append(f"| {c} | {len(arr)} | {hi} |")
    lines.append("")

    if hot:
        lines.append(f"## 🔥 高频必考新题（≥2 篇小红书面经重复出现，共 {len(hot)} 题）")
        lines.append("")
        for idx, x in enumerate(hot, 1):
            comps = " / ".join(x["companies"]) if x["companies"] else "多源合集"
            tags = ", ".join(x["tags"][:5])
            srcs = " ".join(f"[原帖{i}]({u})" for i, u in enumerate(x["source_urls"][:4], 1))
            lines.append(f"{idx}. **[{x['category']}] {x['question']}**  ")
            lines.append(f"   - 频次：**{x['post_count']} 篇提及**（合并 {x['merged_variants_count']} 条表述） ｜ 公司：{comps} ｜ 最新：{x['latest_date']} ｜ 标签：`{tags}` ｜ {srcs}")
        lines.append("")

    lines.append(f"## 完整净增新题清单（按分类，共 {len(new_items)} 题）")
    lines.append("")
    for c in cats:
        arr = by_cat[c]
        lines.append(f"### {c}（{len(arr)} 题）")
        lines.append("")
        for idx, x in enumerate(arr, 1):
            meta = []
            if x["post_count"] >= 2:
                meta.append(f"🔥{x['post_count']}篇")
            if x["companies"]:
                meta.append(" / ".join(x["companies"]))
            if x["latest_date"]:
                meta.append(x["latest_date"])
            if x["tags"]:
                meta.append("`" + ", ".join(x["tags"][:4]) + "`")
            if x["source_urls"]:
                meta.append(" ".join(f"[原帖{i}]({u})" if len(x["source_urls"]) > 1 else f"[原帖]({u})"
                                     for i, u in enumerate(x["source_urls"][:3], 1)))
            lines.append(f"{idx}. **{x['question']}** — " + " ｜ ".join(meta))
        lines.append("")

    if db_dups:
        lines.append(f"## 附录：已命中本地主库而被去重的题目（共 {len(db_dups)} 题）")
        lines.append("")
        for idx, x in enumerate(db_dups, 1):
            lines.append(f"{idx}. {x['question']} → 命中 DB `#{x['db_match_id']}`：{x['db_match_text']}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[FINAL] canonical={len(canonical_all)} new={len(new_items)} hot(>=2)={len(hot)} db_dups={len(db_dups)} vllm_sglang_core={len(vllm_sglang)}")
    print(f"[CATS] {dict(Counter(x['category'] for x in new_items))}")
    print(f"[MD] {md_path}")


if __name__ == "__main__":
    main()
