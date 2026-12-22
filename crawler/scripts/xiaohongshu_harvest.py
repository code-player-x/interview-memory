#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""小红书面经采集器 v6（支持 JSON 配置化检索词、日期窗口预筛、__INITIAL_STATE__ 富字段抓取与断点续传）。

依赖：websocket-client（.venv 内）
用法（项目根目录）：
  python crawler/scripts/xiaohongshu_harvest.py
  python crawler/scripts/xiaohongshu_harvest.py --config crawler/config/xiaohongshu-ai-infra-inference.json
  python crawler/scripts/xiaohongshu_harvest.py --query "vLLM 面经" --query "SGLang 面经" --days 90 \
      --out crawler/data/tmp/xiaohongshu-custom --existing-browser

输出（默认按配置 output_dir 或 crawler/data/tmp/xiaohongshu）：
  posts.jsonl     原始帖子（append/resume 断点续传）
  skipped.jsonl   因时间窗/标题不匹配/空正文跳过的记录，便于复查与断点复用
  progress.json   实时进度状态机：RUNNING / WAIT_VERIFY / NEED_VERIFY / RATE_LIMITED / DONE
"""
import argparse
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from websocket import create_connection
from browser_startup import ensure_browser, ready

CDP = "http://127.0.0.1:9222"
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO_ROOT = BASE.parent
DEFAULT_CONFIG = BASE / "config" / "xiaohongshu-default.json"
DEFAULT_OUT_DIR = BASE / "data" / "tmp" / "xiaohongshu"

VERIFY_WAIT = 300             # 登录/滑块验证最长等待秒数
VERIFY_POLL = 10              # 验证检测间隔
MAX_RETRY_PER_QUERY = 3       # 单 query 重试上限
COARSE_DATE_GRACE_DAYS = 3    # ObjectId 粗筛日期容差（天）
CST = timezone(timedelta(hours=8))

DEFAULT_QUERIES = [
    "AI Agent 面经",
    "大模型 Agent 面试",
    "Agent 开发 面试题",
    "RAG 面经",
    "LLM 算法工程师 面经",
    "智能体 面试 八股",
    "大模型 校招 面经",
    "Agent 实习 面经",
]


def resolve_path(raw_path, default_path):
    if not raw_path:
        return default_path
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def parse_iso_date(value):
    if not value:
        return None
    return date.fromisoformat(str(value).strip())


def load_config(config_path=None):
    path = resolve_path(config_path, DEFAULT_CONFIG)
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    elif config_path:
        raise FileNotFoundError(f"找不到配置文件: {path}")
    else:
        cfg = {}
    return {
        "name": cfg.get("name") or path.stem,
        "queries": list(cfg.get("queries") or DEFAULT_QUERIES),
        "max_notes_per_query": int(cfg.get("max_notes_per_query", 20)),
        "max_scrolls": int(cfg.get("max_scrolls", 6)),
        "days": int(cfg.get("days", 0)),
        "date_from": cfg.get("date_from") or None,
        "date_to": cfg.get("date_to") or None,
        "nav_gap": tuple(cfg.get("nav_gap") or (5.0, 9.0)),
        "include_title_patterns": list(cfg.get("include_title_patterns") or []),
        "exclude_title_patterns": list(cfg.get("exclude_title_patterns") or []),
        "seed_seen_files": list(cfg.get("seed_seen_files") or []),
        "output_dir": cfg.get("output_dir") or "",
        "config_path": str(path),
    }


def compute_date_window(days=0, date_from=None, date_to=None, today=None):
    today = today or datetime.now(CST).date()
    start = parse_iso_date(date_from)
    end = parse_iso_date(date_to)
    if start is None and days and days > 0:
        start = today - timedelta(days=days)
    if end is None and start is not None:
        end = today
    return start, end


def note_id_coarse_date(note_id):
    """小红书 24 位 hex note_id 前 8 位为创建 Unix 时间戳，可用于打开详情页前的低成本粗筛。"""
    if not isinstance(note_id, str) or len(note_id) != 24:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{24}", note_id):
        return None
    try:
        ts = int(note_id[:8], 16)
        dt = datetime.fromtimestamp(ts, tz=CST).date()
        if 2020 <= dt.year <= 2035:
            return dt
    except (ValueError, OSError, OverflowError):
        return None
    return None


def coarse_in_window(note_id, date_from, date_to):
    if not date_from and not date_to:
        return True
    coarse = note_id_coarse_date(note_id)
    if coarse is None:
        return True
    if date_from and coarse < (date_from - timedelta(days=COARSE_DATE_GRACE_DAYS)):
        return False
    if date_to and coarse > (date_to + timedelta(days=COARSE_DATE_GRACE_DAYS)):
        return False
    return True


def exact_date_in_window(date_str, date_from, date_to):
    if not date_from and not date_to:
        return True
    if not date_str:
        return True
    m = re.search(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})", date_str)
    if not m:
        return True
    try:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return True
    if date_from and d < date_from:
        return False
    if date_to and d > date_to:
        return False
    return True


def compile_patterns(patterns):
    return [re.compile(p, re.I) for p in (patterns or []) if p]


def title_matches(title, include_regexes, exclude_regexes):
    text = (title or "").strip()
    if exclude_regexes and any(rx.search(text) for rx in exclude_regexes):
        return False
    if include_regexes:
        if not text:
            return False
        return all(rx.search(text) for rx in include_regexes)
    return True


def connect(existing_browser=False):
    if existing_browser:
        if not ready():
            raise RuntimeError("未发现已启动的调试浏览器（127.0.0.1:9222）；请先启动浏览器或去掉 --existing-browser。")
    else:
        ensure_browser(url="https://www.xiaohongshu.com")
    targets = json.load(urllib.request.urlopen(CDP + "/json", timeout=10))
    pages = [t for t in targets if t.get("type") == "page"]
    xs = [t for t in pages if "xiaohongshu.com" in (t.get("url") or "")]
    if xs:
        page = xs[0]
    elif pages:
        page = pages[0]
    else:
        req = urllib.request.Request(CDP + "/json/new?https://www.xiaohongshu.com", method="PUT")
        page = json.load(urllib.request.urlopen(req, timeout=10))
    return create_connection(page["webSocketDebuggerUrl"], timeout=30)


def send(ws, method, params=None, ctr=[0]):
    ctr[0] += 1
    ws.send(json.dumps({"id": ctr[0], "method": method, "params": params or {}}))
    return ctr[0]


def wait(ws, mid, to=20):
    end = time.time() + to
    while time.time() < end:
        try:
            r = json.loads(ws.recv())
        except Exception:
            continue
        if r.get("id") == mid:
            return r
    return None


def eval_js(ws, expr, await_p=False, to=20):
    mid = send(ws, "Runtime.evaluate",
               {"expression": expr, "returnByValue": True, "awaitPromise": await_p})
    r = wait(ws, mid, to)
    if not r or "result" not in r:
        return None
    v = r["result"]["result"].get("value")
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def navigate(ws, url):
    send(ws, "Page.enable")
    nid = send(ws, "Page.navigate", {"url": url})
    wait(ws, nid, 15)
    time.sleep(1.5)


def wait_for_selector(ws, sel, max_t=12):
    end = time.time() + max_t
    while time.time() < end:
        r = eval_js(ws, "!!document.querySelector(%s)" % json.dumps(sel), to=6)
        if r is True:
            return True
        time.sleep(0.8)
    return False


def detect_block(ws):
    """精准风控识别：区分 300013 平台限流与需要用户处理的登录/滑块验证。
    evaluate 超时(None)保守视为验证页（JS 阻塞是验证页典型特征）。
    """
    r = eval_js(ws, r'''(() => {
      const href = location.href || '';
      const params = new URL(href).searchParams;
      const errCode = params.get('error_code') || '';
      const t = (document.body ? document.body.innerText : '');
      const title = document.title || '';
      const combined = title + ' ' + t.slice(0, 400);
      const rateLimited = errCode === '300013' || /300013|访问频次异常|当前环境异常|操作太频繁/.test(combined);
      const needLogin = /登录后查看搜索结果|扫码登录|立即登录|请先登录/.test(combined);
      const needVerify = /安全验证|滑动验证|请拖动|拖动滑块|人机验证|验证失败|异常请求|请完成安全验证|滑块验证|验证以继续访问/.test(combined);
      const hasContent = !!document.querySelector('#detail-desc')
                        || !!document.querySelector('section.note-item')
                        || !!document.querySelector('.note-content');
      return JSON.stringify({
        errCode,
        rateLimited,
        needLogin,
        needVerify,
        hasContent,
        snippet: t.slice(0, 140),
        href
      });
    })()''', to=8)
    if r is None:
        return {
            "rateLimited": False,
            "needLogin": False,
            "needVerify": True,
            "hasContent": False,
            "verify": True,
            "snippet": "(eval 超时：疑似验证页/JS 阻塞)",
        }
    if not isinstance(r, dict):
        return {"rateLimited": False, "verify": True, "snippet": str(r)[:120]}
    r["verify"] = bool(r.get("needVerify") or r.get("needLogin")) and not bool(r.get("hasContent"))
    return r


def write_progress(prog_path, state):
    prog_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def wait_verify_clear(ws, prog_path, state, total):
    """撞登录/滑块验证后原地轮询，最长 VERIFY_WAIT 秒；用户在浏览器完成后自动继续。"""
    print("[等待验证/登录解除] 最长 %ds，请在 Chrome 窗口中完成登录或安全验证…" % VERIFY_WAIT,
          file=sys.stderr, flush=True)
    end = time.time() + VERIFY_WAIT
    while time.time() < end:
        time.sleep(VERIFY_POLL)
        state.update(status="WAIT_VERIFY", total=total, updated=time.strftime("%H:%M:%S"))
        write_progress(prog_path, state)
        blk = detect_block(ws)
        if blk and blk.get("rateLimited"):
            return "RATE_LIMITED"
        if blk and not blk.get("verify"):
            print("[验证已解除] 继续采集", file=sys.stderr, flush=True)
            state.update(status="RUNNING", total=total, updated=time.strftime("%H:%M:%S"))
            write_progress(prog_path, state)
            return "OK"
    return "TIMEOUT"


def load_seen(out_path, skip_path, seed_files=None):
    seen = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if d.get("id"):
                    seen.add(d["id"])
            except Exception:
                pass
    external_seen = set()
    for raw in (seed_files or []):
        sp = resolve_path(raw, None)
        if sp and sp.exists():
            for line in sp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    if d.get("id"):
                        external_seen.add(d["id"])
                except Exception:
                    pass
    skipped = set()
    if skip_path.exists():
        for line in skip_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if d.get("id") and d.get("reason") in ("coarse_out_of_window", "out_of_date_window", "title_filtered"):
                    skipped.add(d["id"])
            except Exception:
                pass
    return seen, external_seen, skipped


def record_skip(skip_fp, note_id, title, query, reason, extra=None):
    row = {"id": note_id, "title": title, "query": query, "reason": reason}
    if extra:
        row.update(extra)
    skip_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    skip_fp.flush()


def extract_cards_from_page(ws):
    js = r'''(() => {
      const out = [];
      const seen = new Set();
      let hasMore = null;
      const stateSearch = window.__INITIAL_STATE__ && window.__INITIAL_STATE__.search;
      if (stateSearch) {
        if (stateSearch.hasMore && typeof stateSearch.hasMore._value !== 'undefined') {
          hasMore = stateSearch.hasMore._value;
        }
        const feeds = (stateSearch.feeds && stateSearch.feeds._value) || [];
        for (const item of feeds) {
          const id = item && item.id;
          const token = item && (item.xsecToken || item.xsec_token);
          const nc = item && item.noteCard;
          if (!id || !token || !nc || seen.has(id)) continue;
          seen.add(id);
          out.push({
            id: String(id),
            token: String(token),
            title: String(nc.displayTitle || '').trim(),
            type: String(nc.type || '')
          });
        }
      }
      document.querySelectorAll('section.note-item').forEach(sec => {
        const a = sec.querySelector('a.cover') || sec.querySelector('a.title');
        const href = a ? (a.getAttribute('href') || '') : '';
        const m = href.match(/\/(?:search_result|explore)\/([0-9a-zA-Z]+)\?.*?xsec_token=([^&]+)/);
        if (!m) return;
        const id = m[1];
        if (seen.has(id)) return;
        seen.add(id);
        const token = decodeURIComponent(m[2]);
        const tEl = sec.querySelector('a.title span') || sec.querySelector('.title');
        const title = tEl ? tEl.innerText.trim() : '';
        out.push({id, token, title, type: ''});
      });
      return JSON.stringify({hasMore, cards: out});
    })()'''
    res = eval_js(ws, js, to=12)
    if isinstance(res, dict):
        return res.get("hasMore"), res.get("cards") or []
    return None, []


def collect_cards(ws, query, max_scrolls):
    url = "https://www.xiaohongshu.com/search_result?keyword=" + urllib.parse.quote(query) + "&source=web_search_result_notes"
    navigate(ws, url)
    blk = detect_block(ws)
    if blk and blk.get("rateLimited"):
        print("[限流 300013] 搜索页触发限流: %s" % blk.get("snippet"), file=sys.stderr, flush=True)
        return "RATE_LIMITED"
    if blk and blk.get("verify"):
        print("[风控] 搜索页需登录/验证: %s" % blk.get("snippet"), file=sys.stderr, flush=True)
        return "BLOCK"

    ok = wait_for_selector(ws, "section.note-item", max_t=12)
    if not ok:
        blk = detect_block(ws)
        if blk and blk.get("rateLimited"):
            return "RATE_LIMITED"
        if blk and blk.get("verify"):
            return "BLOCK"

    merged = {}
    idle = 0
    for _ in range(max_scrolls):
        blk = detect_block(ws)
        if blk and blk.get("rateLimited"):
            return "RATE_LIMITED"
        if blk and blk.get("verify"):
            return "BLOCK"
        has_more, batch = extract_cards_from_page(ws)
        added = 0
        for c in batch:
            if c["id"] not in merged:
                merged[c["id"]] = c
                added += 1
        if has_more is False and merged:
            break
        if added == 0:
            idle += 1
            if idle >= 2 and merged:
                break
        else:
            idle = 0
        eval_js(ws, "window.scrollBy(0, Math.max(600, window.innerHeight * 0.85));", to=6)
        send(ws, "Input.dispatchMouseEvent",
             {"type": "mouseWheel", "x": 650, "y": 450, "deltaX": 0, "deltaY": 900})
        time.sleep(random.uniform(0.9, 1.6))

    cards = list(merged.values())
    if not cards:
        return "BLOCK"
    return cards


def scrape_note(ws, note_id, token):
    url = "https://www.xiaohongshu.com/explore/%s?xsec_token=%s&xsec_source=pc_search" % (
        note_id, urllib.parse.quote(token, safe="="))
    navigate(ws, url)
    blk = detect_block(ws)
    if blk and blk.get("rateLimited"):
        return "RATE_LIMITED"
    if blk and blk.get("verify"):
        return "BLOCK"

    note_data = None
    for _ in range(10):
        st = eval_js(ws, r'''((noteId) => {
          const t = document.body ? document.body.innerText : '';
          const has404 = /页面不见了|你访问的页面|当前笔记暂时无法浏览|404/.test(t) && t.length < 1200;
          let stateNote = null;
          try {
            const map = window.__INITIAL_STATE__ && window.__INITIAL_STATE__.note && window.__INITIAL_STATE__.note.noteDetailMap;
            const entry = map && (map[noteId] || map[location.pathname.split('/').pop()]);
            if (entry && entry.note && entry.note.noteId) {
              const n = entry.note;
              const imgs = (n.imageList || []).map(im => im.urlDefault || im.urlPre || im.url || '').filter(Boolean);
              const tags = (n.tagList || []).map(tg => tg.name || '').filter(Boolean);
              stateNote = {
                id: String(n.noteId),
                title: String(n.title || '').trim(),
                text: String(n.desc || '').trim(),
                ts: n.time || n.lastUpdateTime || null,
                last_update_ts: n.lastUpdateTime || null,
                tags: tags,
                image_urls: imgs,
                image_count: imgs.length,
                author: (n.user && n.user.nickname) || '',
                interact: n.interactInfo || {}
              };
            }
          } catch (e) {}
          const domTitle = (document.querySelector('#detail-title') || document.querySelector('h1'))?.innerText?.trim() || '';
          const domDesc = (document.querySelector('#detail-desc') || document.querySelector('.note-content'))?.innerText?.trim() || '';
          const domDate = (document.querySelector('#detail-date') || document.querySelector('.bottom-container .date') || document.querySelector('.date'))?.innerText?.trim() || '';
          const domImgs = [...document.querySelectorAll('.swiper-slide img, .note-slider-img img')].map(i => i.src).filter(Boolean);
          return JSON.stringify({has404, stateNote, domTitle, domDesc, domDate, domImgs});
        })(%s)''' % json.dumps(note_id), to=8)
        if not isinstance(st, dict):
            time.sleep(0.8)
            continue
        if st.get("has404"):
            return None
        sn = st.get("stateNote")
        if sn and (sn.get("text") or sn.get("image_count")):
            note_data = sn
            if not note_data.get("date") and sn.get("ts"):
                note_data["date"] = datetime.fromtimestamp(sn["ts"] / 1000.0, tz=CST).date().isoformat()
            break
        if st.get("domDesc") or st.get("domImgs"):
            note_data = {
                "id": note_id,
                "title": st.get("domTitle") or "",
                "text": (st.get("domDesc") or "").strip(),
                "date": st.get("domDate") or "",
                "tags": [],
                "image_urls": list(dict.fromkeys(st.get("domImgs") or [])),
                "image_count": len(set(st.get("domImgs") or [])),
                "author": "",
                "interact": {},
            }
            if len(note_data["text"]) > 40 or note_data["image_count"] > 0:
                break
        time.sleep(0.8)

    if not note_data:
        return None

    clean_text = re.sub(r"^(展开|查看全文|全文)\s*", "", (note_data.get("text") or "").strip())
    img_count = int(note_data.get("image_count") or 0)
    if len(clean_text) < 20 and img_count == 0:
        return None

    return {
        "id": note_id,
        "title": (note_data.get("title") or "").strip(),
        "url": f"https://www.xiaohongshu.com/explore/{note_id}",
        "detail_url": url,
        "text": clean_text[:60000],
        "date": (note_data.get("date") or "").strip(),
        "tags": note_data.get("tags") or [],
        "image_urls": note_data.get("image_urls") or [],
        "image_count": img_count,
        "detail_status": "full_text" if len(clean_text) >= 60 else "image_only",
        "author": note_data.get("author") or "",
        "interact": note_data.get("interact") or {},
    }


def build_arg_parser():
    ap = argparse.ArgumentParser(description="小红书面经配置化采集器（CDP 9222）")
    ap.add_argument("--config", help="JSON 配置文件路径（默认 crawler/config/xiaohongshu-default.json）")
    ap.add_argument("--query", action="append", help="覆盖配置中的检索词，可重复传入多次")
    ap.add_argument("--out", help="输出目录（默认使用配置中的 output_dir 或 crawler/data/tmp/xiaohongshu）")
    ap.add_argument("--days", type=int, help="近 N 天时间窗（0 表示不限，覆盖配置）")
    ap.add_argument("--date-from", help="起始日期 YYYY-MM-DD（覆盖 --days）")
    ap.add_argument("--date-to", help="结束日期 YYYY-MM-DD")
    ap.add_argument("--max-per-query", type=int, help="每个检索词最多落盘帖子数（覆盖配置）")
    ap.add_argument("--max-scrolls", type=int, help="每个搜索页最大滚动轮次（覆盖配置）")
    ap.add_argument("--no-title-filter", action="store_true", help="关闭配置中的标题关键词预筛")
    ap.add_argument("--seed-seen", action="append", help="额外导入已有 posts.jsonl 作为已抓 ID 集合跳过（可重复）")
    ap.add_argument("--existing-browser", action="store_true", help="仅复用已打开的 127.0.0.1:9222 浏览器，不自动拉起")
    return ap


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config)

    queries = list(dict.fromkeys(args.query)) if args.query else cfg["queries"]
    max_per_query = args.max_per_query if args.max_per_query is not None else cfg["max_notes_per_query"]
    max_scrolls = args.max_scrolls if args.max_scrolls is not None else cfg["max_scrolls"]
    days = args.days if args.days is not None else cfg["days"]
    date_from, date_to = compute_date_window(
        days=days,
        date_from=args.date_from or cfg["date_from"],
        date_to=args.date_to or cfg["date_to"],
    )
    nav_gap = cfg["nav_gap"]
    include_rx = [] if args.no_title_filter else compile_patterns(cfg["include_title_patterns"])
    exclude_rx = [] if args.no_title_filter else compile_patterns(cfg["exclude_title_patterns"])

    out_dir = resolve_path(args.out or cfg["output_dir"], DEFAULT_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "posts.jsonl"
    skip_path = out_dir / "skipped.jsonl"
    prog_path = out_dir / "progress.json"

    ws = connect(existing_browser=args.existing_browser)
    send(ws, "Runtime.enable")
    send(ws, "Emulation.setFocusEmulationEnabled", {"enabled": True})
    send(ws, "Page.setWebLifecycleState", {"state": "active"})

    seed_files = list(dict.fromkeys([*cfg["seed_seen_files"], *(args.seed_seen or [])]))
    seen, external_seen, skipped = load_seen(out_path, skip_path, seed_files=seed_files)
    total = len(seen)
    all_seen = seen | external_seen
    state = {
        "status": "RUNNING",
        "config": cfg["name"],
        "output_dir": str(out_dir),
        "date_from": date_from.isoformat() if date_from else None,
        "date_to": date_to.isoformat() if date_to else None,
        "query_index": 0,
        "query": "",
        "queries_total": len(queries),
        "total": total,
        "seed_skipped_base": len(external_seen),
        "updated": time.strftime("%H:%M:%S"),
    }
    write_progress(prog_path, state)

    mode = "resume" if (total or skipped) else "fresh"
    print(
        f"[start] {mode} config={cfg['name']} queries={len(queries)} "
        f"window={state['date_from']}..{state['date_to']} seen={total} seed_skip={len(external_seen)} out={out_dir}",
        file=sys.stderr,
        flush=True,
    )

    with out_path.open("a", encoding="utf-8") as out_fp, skip_path.open("a", encoding="utf-8") as skip_fp:
        qi = 0
        while qi < len(queries):
            q = queries[qi]
            retry = 0
            while True:
                retry += 1
                state.update(status="RUNNING", query_index=qi, query=q, total=total, updated=time.strftime("%H:%M:%S"))
                write_progress(prog_path, state)

                cards = collect_cards(ws, q, max_scrolls)
                if cards == "RATE_LIMITED":
                    state.update(
                        status="RATE_LIMITED",
                        query_index=qi,
                        query=q,
                        total=total,
                        msg="触发小红书 300013 访问限流，已安全暂停，请稍后重跑续传。",
                        updated=time.strftime("%H:%M:%S"),
                    )
                    write_progress(prog_path, state)
                    print(f"[stop] RATE_LIMITED (300013) @ query={q}", file=sys.stderr, flush=True)
                    ws.close()
                    return
                if cards == "BLOCK":
                    if retry > MAX_RETRY_PER_QUERY:
                        print(f"[skip] {q} 重试 {retry - 1} 次仍异常，跳过", file=sys.stderr, flush=True)
                        break
                    res = wait_verify_clear(ws, prog_path, state, total)
                    if res == "RATE_LIMITED":
                        state.update(status="RATE_LIMITED", query_index=qi, query=q, total=total,
                                     msg="验证等待期间触发 300013 限流，已安全停止。",
                                     updated=time.strftime("%H:%M:%S"))
                        write_progress(prog_path, state)
                        ws.close()
                        return
                    if res != "OK":
                        state.update(
                            status="NEED_VERIFY",
                            query_index=qi,
                            query=q,
                            total=total,
                            msg=f"验证/登录等待超时（{VERIFY_WAIT}s），请在浏览器完成后重跑续传。",
                            updated=time.strftime("%H:%M:%S"),
                        )
                        write_progress(prog_path, state)
                        print(f"[stop] NEED_VERIFY timeout @ {q}", file=sys.stderr, flush=True)
                        ws.close()
                        return
                    continue

                got = 0
                filtered_date = 0
                filtered_title = 0
                progressed = True
                for c in cards:
                    if got >= max_per_query:
                        break
                    nid = c["id"]
                    if nid in all_seen or nid in skipped:
                        continue
                    if not title_matches(c.get("title", ""), include_rx, exclude_rx):
                        filtered_title += 1
                        skipped.add(nid)
                        record_skip(skip_fp, nid, c.get("title", ""), q, "title_filtered")
                        continue
                    if not coarse_in_window(nid, date_from, date_to):
                        filtered_date += 1
                        skipped.add(nid)
                        coarse = note_id_coarse_date(nid)
                        record_skip(skip_fp, nid, c.get("title", ""), q, "coarse_out_of_window",
                                    {"coarse_date": coarse.isoformat() if coarse else None})
                        continue

                    d = scrape_note(ws, nid, c["token"])
                    if d == "RATE_LIMITED":
                        state.update(
                            status="RATE_LIMITED",
                            query_index=qi,
                            query=q,
                            total=total,
                            msg=f"详情页 {nid} 触发 300013 限流，已安全停止，重跑可续传。",
                            updated=time.strftime("%H:%M:%S"),
                        )
                        write_progress(prog_path, state)
                        print(f"[stop] RATE_LIMITED (300013) @ note={nid}", file=sys.stderr, flush=True)
                        ws.close()
                        return
                    if d == "BLOCK":
                        if retry > MAX_RETRY_PER_QUERY:
                            progressed = False
                            break
                        res = wait_verify_clear(ws, prog_path, state, total)
                        if res == "RATE_LIMITED":
                            state.update(status="RATE_LIMITED", query_index=qi, query=q, total=total,
                                         msg="详情页验证等待期间触发 300013 限流，已安全停止。",
                                         updated=time.strftime("%H:%M:%S"))
                            write_progress(prog_path, state)
                            ws.close()
                            return
                        if res != "OK":
                            state.update(
                                status="NEED_VERIFY",
                                query_index=qi,
                                query=q,
                                total=total,
                                msg=f"详情页验证等待超时（{VERIFY_WAIT}s），请在浏览器解开后重跑续传。",
                                updated=time.strftime("%H:%M:%S"),
                            )
                            write_progress(prog_path, state)
                            print(f"[stop] NEED_VERIFY timeout @ note {nid}", file=sys.stderr, flush=True)
                            ws.close()
                            return
                        progressed = False
                        break

                    if not d:
                        record_skip(skip_fp, nid, c.get("title", ""), q, "empty_or_404")
                        time.sleep(random.uniform(*nav_gap))
                        continue
                    if not exact_date_in_window(d.get("date", ""), date_from, date_to):
                        filtered_date += 1
                        skipped.add(nid)
                        record_skip(skip_fp, nid, d.get("title") or c.get("title", ""), q,
                                    "out_of_date_window", {"date": d.get("date", "")})
                        time.sleep(random.uniform(*nav_gap))
                        continue

                    if not d["title"] and c["title"]:
                        d["title"] = c["title"]
                    d["query"] = q
                    out_fp.write(json.dumps(d, ensure_ascii=False) + "\n")
                    out_fp.flush()
                    seen.add(nid)
                    all_seen.add(nid)
                    got += 1
                    total += 1
                    state.update(status="RUNNING", query_index=qi, query=q, total=total, updated=time.strftime("%H:%M:%S"))
                    write_progress(prog_path, state)
                    time.sleep(random.uniform(*nav_gap))

                if progressed:
                    print(
                        f"[ok] {q}: 扫描 {len(cards)} 卡, 入库 +{got}, 标题滤掉 {filtered_title}, "
                        f"超期滤掉 {filtered_date} (累计 {total})",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
            qi += 1

    state.update(status="DONE", total=total, updated=time.strftime("%H:%M:%S"))
    write_progress(prog_path, state)
    ws.close()
    print(f"DONE total={total}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
