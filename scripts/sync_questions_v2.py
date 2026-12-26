#!/usr/bin/env python3
"""Backed-up, in-place synchronization of the reviewed corpus to local SQLite.

Default is a read-only plan. --write updates existing IDs and adds missing rows.
--prune also removes obsolete questions_v2 rows, but refuses if they have any
question_id references. Never changes learning records or other platforms.
The source-ID side table is ignored by older app versions, so no app schema
upgrade is needed. A complete SQLite backup is produced before every change.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import warnings

try:
    from .import_questions_v2 import DEFAULT_SOURCE, load_questions
except ImportError:
    from import_questions_v2 import DEFAULT_SOURCE, load_questions

MAP_TABLE = "question_source_map"
DELETE_TRIGGER = "question_source_map_on_question_delete"
FIELDS = ("platform", "category", "tags", "difficulty", "question_text", "reference_answer", "keywords")


def historical_titles(source: Path) -> dict[str, set[str]]:
    aliases = defaultdict(set)
    for archive in sorted((source.parent / "review_archive").glob("*.jsonl")):
        for line in archive.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            item = record["item"]
            title = (item.get("title") or "").strip()
            if title:
                aliases[item["id"]].add(title)
            # The original scrape can predate several published titles. Older
            # databases without a source map may contain any of those titles.
            previous = record.get("previous_titles", [])
            if not isinstance(previous, list) or not all(isinstance(t, str) and t.strip() for t in previous):
                raise ValueError(f"无效的历史题面列表: {archive} ({item['id']})")
            aliases[item["id"]].update(t.strip() for t in previous)
    return aliases


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sync_database(path: Path, source: Path = DEFAULT_SOURCE, *, write: bool = False, prune: bool = False) -> dict:
    questions = {item["source_id"]: item for item in load_questions(source, with_source_id=True)}
    aliases = historical_titles(source)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"数据库文件不存在: {path}")
    path = path.resolve(strict=True)
    uri = path.as_uri()
    conn = sqlite3.connect(uri + ("?mode=rw" if write else "?mode=ro"), uri=True, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    backup = None
    try:
        # Prevent an answer/note edit between planning, reference checks and write.
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        schema_updates = int(MAP_TABLE not in tables) + int(DELETE_TRIGGER not in triggers)
        rows = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM questions WHERE platform='questions_v2'")}
        mappings = dict(conn.execute(f"SELECT source_id, question_id FROM {MAP_TABLE}")) if MAP_TABLE in tables else {}
        owners = {qid: sid for sid, qid in mappings.items()}
        assignments = {}
        used = set()
        for sid in questions:
            if sid in mappings and mappings[sid] in rows:
                assignments[sid] = mappings[sid]
                used.add(mappings[sid])
            elif sid in mappings and conn.execute("SELECT 1 FROM questions WHERE id=?", (mappings[sid],)).fetchone():
                raise ValueError(f"源 ID {sid} 对应题目的平台已改变，拒绝覆盖")

        # Unified candidate matching across current titles and historical aliases
        # for all unmapped source IDs: any ambiguity (1 source -> N rows or
        # N sources -> 1 row, including current vs historical title overlap) must fail.
        sid_candidates: dict[str, list[int]] = {}
        qid_claimants: dict[int, list[str]] = defaultdict(list)
        for sid, item in questions.items():
            if sid in assignments:
                continue
            titles = {item["question_text"]} | aliases.get(sid, set())
            candidates = sorted(
                qid for qid, row in rows.items()
                if qid not in used
                and (qid not in owners or owners[qid] == sid)
                and row["question_text"] in titles
            )
            if candidates:
                sid_candidates[sid] = candidates
                for qid in candidates:
                    qid_claimants[qid].append(sid)

        for sid, candidates in sid_candidates.items():
            if len(candidates) > 1:
                raise ValueError(f"源 ID {sid} 匹配多个数据库题目 {candidates}，需人工确认")
        for qid, claimants in qid_claimants.items():
            if len(claimants) > 1:
                raise ValueError(
                    f"数据库题目 {qid} 匹配多个源 ID {sorted(claimants)}，需人工确认"
                )
        for sid, candidates in sid_candidates.items():
            qid = candidates[0]
            assignments[sid] = qid
            used.add(qid)

        obsolete = sorted(set(rows) - used)
        obsolete_set = set(obsolete)
        referenced = defaultdict(set)
        for table in tables - {"questions", MAP_TABLE}:
            columns = {r[1] for r in conn.execute(f"PRAGMA table_info({_quote(table)})")}
            if "question_id" in columns:
                for (qid,) in conn.execute(f"SELECT DISTINCT question_id FROM {_quote(table)}"):
                    if qid in obsolete_set:
                        referenced[qid].add(table)
        updates = [sid for sid, qid in assignments.items()
                   if any(rows[qid].get(field) != questions[sid][field] for field in FIELDS)]
        additions = sorted(set(questions) - set(assignments))
        map_changes = sum(mappings.get(sid) != qid for sid, qid in assignments.items())
        report = {
            "source_count": len(questions), "matched": len(assignments),
            "updated": len(updates), "added": len(additions),
            "obsolete_ids": obsolete, "pruned": len(obsolete) if prune else 0,
            "blocked_references": {str(qid): sorted(names) for qid, names in referenced.items()},
            "mapping_updates": map_changes, "written": False, "backup": None,
            "schema_updates": schema_updates,
        }
        if not write:
            return report
        if prune and referenced:
            raise ValueError(f"拒绝删除有关联学习记录的旧题：{report['blocked_references']}")
        if not (updates or additions or map_changes or schema_updates or (prune and obsolete)):
            return report

        backup_dir = path.parent / "backups"
        backup_dir.mkdir(exist_ok=True)
        fd, raw_partial_path = tempfile.mkstemp(
            prefix="before-corpus-sync-", suffix=".db.partial", dir=backup_dir
        )
        os.close(fd)
        partial_path = Path(raw_partial_path)
        final_path = partial_path.with_name(partial_path.name.removesuffix(".partial"))
        published = False
        try:
            # A separate read connection snapshots the pre-write DB while this
            # connection holds the reserved write lock; backing up it would block.
            with contextlib.closing(sqlite3.connect(uri + "?mode=ro", uri=True, timeout=30)) as reader, \
                 contextlib.closing(sqlite3.connect(partial_path)) as destination:
                reader.backup(destination)
                mode_row = destination.execute("PRAGMA journal_mode=DELETE").fetchone()
                if not mode_row or str(mode_row[0]).lower() != "delete":
                    raise RuntimeError(
                        f"备份日志模式切换失败: {mode_row[0] if mode_row else None}"
                    )
                check = destination.execute("PRAGMA integrity_check").fetchone()
                if not check or check[0] != "ok":
                    raise RuntimeError(f"备份完整性检查失败: {check[0] if check else None}")
            os.replace(partial_path, final_path)
            published = True
            backup = str(final_path)
        finally:
            cleanup_targets = []
            if not published:
                cleanup_targets.append(partial_path)
            cleanup_targets.extend(Path(f"{partial_path}{suffix}") for suffix in ("-wal", "-shm", "-journal"))
            for target in cleanup_targets:
                try:
                    target.unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    warnings.warn(
                        f"无法清理同步临时备份文件 {target}: {cleanup_exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        conn.execute(f"CREATE TABLE IF NOT EXISTS {MAP_TABLE} (source_id TEXT PRIMARY KEY, question_id INTEGER NOT NULL UNIQUE)")
        # Legacy app deletes and --replace must also detach source identity.
        # Otherwise SQLite could reuse a row ID and map it to the wrong source.
        conn.execute(f"CREATE TRIGGER IF NOT EXISTS {DELETE_TRIGGER} AFTER DELETE ON questions "
                     f"BEGIN DELETE FROM {MAP_TABLE} WHERE question_id=OLD.id; END")
        setters = ", ".join(f"{field}=?" for field in FIELDS)
        for sid in updates:
            conn.execute(f"UPDATE questions SET {setters} WHERE id=?",
                         tuple(questions[sid][field] for field in FIELDS) + (assignments[sid],))
        # Insert before prune to avoid reusing the IDs of retired questions.
        for sid in additions:
            result = conn.execute(
                f"INSERT INTO questions ({', '.join(FIELDS)}, created_at) VALUES ({', '.join('?' for _ in FIELDS)}, CURRENT_TIMESTAMP)",
                tuple(questions[sid][field] for field in FIELDS),
            )
            assignments[sid] = result.lastrowid
        if prune:
            for qid in obsolete:
                conn.execute(f"DELETE FROM {MAP_TABLE} WHERE question_id=?", (qid,))
                conn.execute("DELETE FROM questions WHERE id=? AND platform='questions_v2'", (qid,))
        # Discard dangling mappings left by normal question deletion.
        conn.execute(f"DELETE FROM {MAP_TABLE} WHERE question_id NOT IN (SELECT id FROM questions)")
        for sid, qid in assignments.items():
            conn.execute(f"INSERT INTO {MAP_TABLE} (source_id,question_id) VALUES (?,?) ON CONFLICT(source_id) DO UPDATE SET question_id=excluded.question_id", (sid, qid))
        if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("同步后的 SQLite 完整性检查失败")
        conn.commit()
        report.update(written=True, backup=backup)
        return report
    except Exception as exc:
        conn.rollback()
        if backup:
            raise RuntimeError(f"同步失败，已回滚；原库备份：{backup}") from exc
        raise
    finally:
        if conn.in_transaction:
            conn.rollback()
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--write", action="store_true", help="备份后原位更新；默认只预览")
    parser.add_argument("--prune", action="store_true", help="清理不再属于源题库且无学习记录的旧题")
    args = parser.parse_args()
    print(json.dumps(sync_database(args.database, args.source, write=args.write, prune=args.prune), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
