#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export all curated questions + category metadata from data/interview_memory.db into
mobile/www/offline-bank.json so the Android APK works 100% standalone offline.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

MOBILE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = MOBILE_DIR.parent
DB_PATH = REPO_ROOT / "data" / "interview_memory.db"
OUT_PATH = MOBILE_DIR / "www" / "offline-bank.json"

sys.path.insert(0, str(REPO_ROOT))
from backend.app import _category_description, _category_icon  # noqa: E402


def main():
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, platform, category, tags, difficulty, question_text, reference_answer, keywords "
            "FROM questions ORDER BY id ASC"
        ).fetchall()
        meta_rows = {
            r["name"]: {"icon": r["icon"], "description": r["description"]}
            for r in conn.execute("SELECT name, icon, description FROM category_meta").fetchall()
        }
    finally:
        conn.close()

    questions = []
    cat_counts = Counter()
    for r in rows:
        cat = (r["category"] or "").strip() or "未分类"
        cat_counts[cat] += 1
        questions.append({
            "id": int(r["id"]),
            "platform": r["platform"] or "",
            "category": cat,
            "tags": r["tags"] or "",
            "difficulty": int(r["difficulty"]) if r["difficulty"] is not None else 2,
            "question_text": r["question_text"] or "",
            "reference_answer": r["reference_answer"] or "",
            "keywords": r["keywords"] or "",
        })

    categories = []
    for name, count in sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        m = meta_rows.get(name, {})
        categories.append({
            "name": name,
            "count": count,
            "icon": m.get("icon") or _category_icon(name),
            "description": m.get("description") or _category_description(name),
        })

    payload = {
        "version": "1.1.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "total": len(questions),
        "categories": categories,
        "questions": questions,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    OUT_PATH.write_bytes(encoded)
    print(f"[offline-bank] Exported {len(questions)} questions across {len(categories)} categories -> {OUT_PATH} ({len(encoded)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
