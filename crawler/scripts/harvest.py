#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent 面经收割机 · 一键增量调度器。

用法：
    # 采集 + 抽取去重 全链路（默认）
    python harvest.py --source all
    # 只采集某源（登录墙源撞验证会自动等待，重跑即 resume 续传）
    python harvest.py --source xiaohongshu
    python harvest.py --source juejin
    python harvest.py --source v2ex
    python harvest.py --source maimai        # 需先在 Chrome 登录脉脉
    python harvest.py --source nowcoder
    python harvest.py --source zhihu         # 需先在 Chrome 登录知乎
    python harvest.py --source github        # AI Infra 仓库 Markdown 采集 + 抽题
    python harvest.py --source onepoint3acres # 海外面经版公开标题索引
    # 只跑后处理（抽取+去重，产出 shortlist/refined 供挑题）
    python harvest.py --source juejin --stage process
    # 只读取已有候选，生成 OpenAI 语义去重报告
    python harvest.py --source github --stage report
    # 抽题后追加语义报告（需 OPENAI_API_KEY 环境变量）
    python harvest.py --source github --stage process --openai-report

说明：
- 采集和后处理复用当前 Python；需安装 crawler/requirements.txt。
- 所有 CDP 源串行复用同一 Chrome 标签，请勿并行启动多个采集。
- 登录墙源（小红书/脉脉/知乎）撞滑块验证会原地等待，最长 300s，期间在浏览器滑掉即可续抓。
- 知乎为强登录墙 + 强反爬，必须先在 Chrome 登录 zhihu.com 再跑，否则详情页正文残缺被跳过。
"""
import subprocess
import argparse
import os
import sys
from pathlib import Path
from browser_startup import ensure_browser

VENV = Path(sys.executable)
MANAGED = Path(sys.executable)
HERE = Path(__file__).resolve().parent
BROWSER_SOURCES = ["xiaohongshu", "juejin", "v2ex", "maimai", "nowcoder", "zhihu"]
SOURCES = [*BROWSER_SOURCES, "github", "onepoint3acres"]


def collect(source):
    if source in BROWSER_SOURCES:
        ensure_browser()
    script = HERE / f"{source}_harvest.py"
    if not script.exists():
        print(f"[collect] 无采集脚本: {script}")
        return
    print(f"\n===== COLLECT {source} =====")
    subprocess.run([str(VENV), str(script)], check=True)


def process(source):
    if source == "onepoint3acres":
        print("[onepoint3acres] 仅索引标题和链接，结果见 data/tmp/onepoint3acres/index.jsonl")
        return
    print(f"\n===== PROCESS {source} =====")
    subprocess.run([str(MANAGED), str(HERE / "process_source.py"), "--source", source], check=True)


def semantic_report(source, max_questions=100, top_k=8):
    if source == "onepoint3acres":
        print("[onepoint3acres] 标题索引不作为题目参与语义判重，已跳过报告。")
        return
    subprocess.run([
        str(MANAGED), str(HERE / "openai_dedup_report.py"), "--source", source,
        "--max-questions", str(max_questions), "--top-k", str(top_k),
    ], check=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=SOURCES + ["all"])
    ap.add_argument("--stage", choices=["collect", "process", "report", "all"], default="all")
    ap.add_argument("--openai-report", action="store_true",
                    help="抽题后额外生成 OpenAI 语义去重报告，不改写题库")
    ap.add_argument("--dedup-max-questions", type=int, default=100,
                    help="每源最多报告多少道候选题（默认100）")
    ap.add_argument("--dedup-top-k", type=int, default=8, help="每题召回的相似题数量（默认8）")
    a = ap.parse_args(argv)
    reporting = a.openai_report or a.stage == "report"
    if reporting:
        if a.stage == "collect":
            ap.error("--openai-report 需要 --stage process 或 all；已有候选可用 --stage report")
        if a.source == "onepoint3acres":
            ap.error("一亩三分地仅采集帖子标题索引，不支持题目语义去重报告")
        if a.dedup_max_questions < 1 or not 1 <= a.dedup_top_k <= 50:
            ap.error("--dedup-max-questions 必须为正整数，--dedup-top-k 必须在 1 到 50 之间")
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            ap.error("请通过环境变量 OPENAI_API_KEY 配置 API Key")
    srcs = SOURCES if a.source == "all" else [a.source]
    for s in srcs:
        if a.stage in ("collect", "all"):
            collect(s)
        if a.stage in ("process", "all"):
            process(s)
        if reporting:
            semantic_report(s, a.dedup_max_questions, a.dedup_top_k)


if __name__ == "__main__":
    main()
