#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a manifest of Xiaohongshu screenshot images that benefit from multimodal vision verification."""
import argparse
import json
from pathlib import Path
import re


def clean_len(txt):
    return len(re.sub(r"#[^\s#]+\[话题\]#|#\S+|\s+", "", txt or ""))


def inspect_dir(out_dir):
    out_dir = Path(out_dir).resolve()
    ep = out_dir / "posts_enriched.jsonl"
    if not ep.exists():
        return []
    imgs_dir = out_dir / "images"
    posts = [json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = []
    for p in posts:
        nid = p["id"]
        base_txt = (p.get("text") or "").split("--- 配图 OCR ---")[0]
        base_n = clean_len(base_txt)
        pngs = sorted(imgs_dir.glob(f"{nid}_*.png"))
        if not pngs:
            continue
        selected_imgs = []
        for idx, png in enumerate(pngs):
            txt_p = png.with_suffix(".txt")
            ocr = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else ""
            # Always include failed/missing OCR images, dense content pages (len >= 140),
            # or non-cover images on pure-image posts (base_n < 150 and len >= 40)
            ocr_failed = not txt_p.exists()
            is_dense = len(ocr) >= 140
            is_pure_post_img = (base_n < 150 and (len(ocr) >= 40 or idx > 0))
            if ocr_failed or is_dense or is_pure_post_img:
                selected_imgs.append({
                    "png": str(png),
                    "ocr_failed": ocr_failed,
                    "ocr_len": len(ocr),
                    "ocr_preview": ocr[:160].replace("\n", " "),
                })
        if selected_imgs:
            manifest.append({
                "id": nid,
                "date": p.get("date", ""),
                "query": p.get("query", ""),
                "title": p.get("title", ""),
                "url": p.get("url", ""),
                "base_clean_len": base_n,
                "images": selected_imgs,
            })
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    m = inspect_dir(args.dir)
    Path(args.out).write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    total_imgs = sum(len(x["images"]) for x in m)
    failed_imgs = sum(1 for x in m for im in x["images"] if im["ocr_failed"])
    print(f"[manifest] dir={Path(args.dir).name} posts={len(m)} vision_imgs={total_imgs} ocr_failed={failed_imgs}")
    for x in m[:15]:
        print(f"  {x['date']} imgs={len(x['images'])} base={x['base_clean_len']} | {x['title'][:38]}")


if __name__ == "__main__":
    main()
