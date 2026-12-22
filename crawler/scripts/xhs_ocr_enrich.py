#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel image downloader + Windows WinRT Chinese OCR enricher for Xiaohongshu posts.

Downloads images only for posts where the interview questions are likely inside images
(short body text or explicit image pointers), caches both PNG and OCR .txt files so
incremental reruns only process newly crawled posts, and writes posts_enriched.jsonl.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

IMAGE_HINTS = ("图里", "见图", "看图", "长图", "图片", "p2", "图2", "图1", "详见图", "整理在图")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Referer": "https://www.xiaohongshu.com/",
}

OCR_PS1 = r'''
param([string]$ImgDir)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]
$getTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await-Value($op, $type) {
    $task = $getTask.MakeGenericMethod($type).Invoke($null, @($op))
    $task.Wait()
    $task.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('zh-Hans-CN'))
if (-not $engine) { throw "Cannot initialize zh-Hans-CN Windows OCR engine" }
$done = 0
$err = 0
Get-ChildItem -LiteralPath $ImgDir -Filter '*.png' | Sort-Object Name | ForEach-Object {
    $img = $_
    $out = Join-Path $img.DirectoryName ($img.BaseName + '.txt')
    if (-not (Test-Path -LiteralPath $out)) {
        try {
            $file = Await-Value ([Windows.Storage.StorageFile]::GetFileFromPathAsync($img.FullName)) ([Windows.Storage.StorageFile])
            $stream = Await-Value ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
            $decoder = Await-Value ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await-Value ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $result = Await-Value ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $lines = @($result.Lines | ForEach-Object { $_.Text })
            [IO.File]::WriteAllLines($out, [string[]]$lines, [Text.UTF8Encoding]::new($false))
            $bitmap.Dispose()
            $stream.Dispose()
            $done++
        } catch {
            $err++
            Write-Output ("OCR_ERR " + $img.Name + " " + $_.Exception.Message)
        }
    }
}
Write-Output ("OCR_DONE newly_processed=" + $done + " errors=" + $err)
'''


def clean_body_len(text):
    stripped = re.sub(r"#[^\s#]+\[话题\]#|#\S+", "", text or "")
    return len(re.sub(r"\s+", "", stripped))


def needs_ocr(post, max_clean_len=300):
    urls = post.get("image_urls") or []
    if not urls:
        return False
    text = post.get("text") or ""
    if clean_body_len(text) < max_clean_len:
        return True
    low = text.lower()
    return any(h in low for h in IMAGE_HINTS)


def download_and_convert(url, dst_png):
    if dst_png.exists() and dst_png.stat().st_size > 100:
        return "cached"
    from PIL import Image
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read()
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        max_dim = 2400
        if max(im.size) > max_dim:
            im.thumbnail((max_dim, max_dim))
        im.save(dst_png, format="PNG")
    return "downloaded"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download images and run Windows Chinese OCR for image-heavy Xiaohongshu posts.")
    ap.add_argument("--dir", required=True, help="Directory containing posts.jsonl")
    ap.add_argument("--max-images-per-post", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite-posts", action="store_true",
                    help="Also write merged OCR text back to posts_enriched.jsonl (and optionally overwrite posts.jsonl)")
    args = ap.parse_args(argv)

    out_dir = Path(args.dir).resolve()
    posts_path = out_dir / "posts.jsonl"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    posts = []
    for l in posts_path.read_text(encoding="utf-8", errors="replace").split("\n"):
        if not l.strip():
            continue
        try:
            posts.append(json.loads(l))
        except json.JSONDecodeError:
            continue
    targets = [p for p in posts if needs_ocr(p)]

    jobs = []
    for p in targets:
        nid = p["id"]
        for idx, url in enumerate((p.get("image_urls") or [])[:args.max_images_per_post]):
            jobs.append((nid, idx, url, img_dir / f"{nid}_{idx:02d}.png"))

    print(f"[ocr] posts={len(posts)} ocr_candidates={len(targets)} images={len(jobs)}", flush=True)

    dl_ok = dl_cached = dl_err = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(download_and_convert, url, dst): (nid, idx) for nid, idx, url, dst in jobs}
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                    if res == "cached":
                        dl_cached += 1
                    else:
                        dl_ok += 1
                except Exception as e:
                    dl_err += 1
                    print(f"[dl_err] {futs[fut]}: {e}", file=sys.stderr)
    print(f"[dl] downloaded={dl_ok} cached={dl_cached} errors={dl_err}", flush=True)

    ps_script = out_dir / "_run_ocr.ps1"
    ps_script.write_text(OCR_PS1, encoding="utf-8")
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script), "-ImgDir", str(img_dir)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    if proc.stdout.strip():
        print(proc.stdout.strip(), flush=True)
    if proc.stderr.strip():
        print(proc.stderr.strip(), file=sys.stderr, flush=True)

    enriched = []
    ocr_posts = 0
    for p in posts:
        nid = p["id"]
        txt_parts = []
        for idx in range(min(len(p.get("image_urls") or []), args.max_images_per_post)):
            tp = img_dir / f"{nid}_{idx:02d}.txt"
            if tp.exists():
                content = tp.read_text(encoding="utf-8").strip()
                if content:
                    txt_parts.append(f"[图{idx + 1}]\n{content}")
        row = dict(p)
        if txt_parts:
            ocr_text = "\n\n".join(txt_parts)
            row["ocr_text"] = ocr_text
            base_text = (row.get("text") or "").strip()
            row["text"] = (base_text + "\n\n--- 配图 OCR ---\n" + ocr_text).strip()
            ocr_posts += 1
        enriched.append(row)

    enriched_path = out_dir / "posts_enriched.jsonl"
    with enriched_path.open("w", encoding="utf-8") as fp:
        for row in enriched:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[done] wrote {enriched_path} (posts={len(enriched)}, with_ocr={ocr_posts})", flush=True)


if __name__ == "__main__":
    main()
