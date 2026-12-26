"""Regression checks for deterministic corpus cleanup helpers."""
import sys
import json
import re
from pathlib import Path


CURATION_DIR = Path(__file__).resolve().parents[1] / "crawler" / "questions_v2"
if str(CURATION_DIR) not in sys.path:
    sys.path.insert(0, str(CURATION_DIR))

from curate_full_v2 import collapse_accidental_leading_repeat  # noqa: E402


def test_reediting_moved_question_keeps_first_archive(tmp_path, monkeypatch):
    import curate_full_v2 as curator

    authored = tmp_path / "authored"
    authored.mkdir()
    archive = tmp_path / "review_archive"
    archive.mkdir()
    first = archive / "second_pass_originals.jsonl"
    later = archive / "third_pass_extra_originals.jsonl"
    original = {"id": "q3821", "title": "How does FlashAttention work?", "answer": "first"}
    row = {"domain": "llm-basics", "item": original, "destination": "ai-cuda", "merged_into": None}
    first.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (authored / "ai-cuda.jsonl").write_text(
        json.dumps(dict(original, answer="intermediate")) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(curator, "ROOT", tmp_path)
    monkeypatch.setattr(curator, "AUTHORED", authored)
    monkeypatch.setattr(curator, "DOMAINS", {"ai-cuda": "CUDA"})
    monkeypatch.setattr(curator, "ALL_MERGED_INTO", {})
    monkeypatch.setattr(curator, "should_drop", lambda item, name: False)
    monkeypatch.setattr(curator, "destination_for", lambda name, item: name)
    monkeypatch.setattr(curator, "curate_item", lambda item: dict(item, answer="latest"))

    for _ in range(2):
        assert curator.curate_domains()["ai-cuda"][0]["answer"] == "latest"
        assert json.loads(first.read_text(encoding="utf-8")) == row
        assert later.read_bytes() == b""


def test_repeated_renames_preserve_original_and_published_titles(tmp_path, monkeypatch):
    import curate_full_v2 as curator
    from scripts.sync_questions_v2 import historical_titles

    authored = tmp_path / "authored"
    authored.mkdir()
    original = {"id": "q1", "title": "原题", "answer": "原答"}
    (authored / "agent.jsonl").write_text(json.dumps(original) + "\n", encoding="utf-8")
    monkeypatch.setattr(curator, "ROOT", tmp_path)
    monkeypatch.setattr(curator, "AUTHORED", authored)
    monkeypatch.setattr(curator, "DOMAINS", {"agent": "Agent"})
    monkeypatch.setattr(curator, "ALL_MERGED_INTO", {})
    monkeypatch.setattr(curator, "should_drop", lambda item, name: False)
    monkeypatch.setattr(curator, "curate_item", dict)
    archive = tmp_path / "review_archive" / "second_pass_originals.jsonl"
    for title in ("第一版", "第二版", "第三版", "第三版"):
        monkeypatch.setattr(curator, "ALL_TITLE_REWRITES", {"q1": title})
        assert curator.curate_domains()["agent"][0]["title"] == title
    row = json.loads(archive.read_text(encoding="utf-8"))
    assert row["item"] == original
    assert row["previous_titles"] == ["第一版", "第二版"]
    assert historical_titles(authored)["q1"] == {"原题", "第一版", "第二版"}


def test_topic_corrections_replay_without_changing_identity_or_sources():
    from curate_full_v2 import TOPIC_FIXES, curate_item, destination_for

    remaining = set(TOPIC_FIXES)
    for path in (CURATION_DIR / "authored").glob("[!_]*.jsonl"):
        for item in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            qid = item["id"]
            if qid not in TOPIC_FIXES:
                continue
            remaining.remove(qid)
            fix = TOPIC_FIXES[qid]
            assert path.stem == fix.get("domain", path.stem), qid
            assert destination_for(path.stem, item) == path.stem, qid
            # Replaying only the final fields also guards against legacy
            # overrides silently bringing back the previous answer.
            previous = dict(item)
            for field, value in fix.items():
                if field != "domain":
                    assert item[field] == value, (qid, field)
                    previous[field] = "旧内容"
            assert curate_item(previous) == item, qid
    assert not remaining


def test_collapse_only_an_exact_adjacent_leading_repeat():
    repeated = (
        "开头这句话足够长，用来模拟抓取器重复拼接的正文。"
        "开头这句话足够长，用来模拟抓取器重复拼接的正文。"
        "后续说明仍应保留。"
    )
    assert collapse_accidental_leading_repeat(repeated) == (
        "开头这句话足够长，用来模拟抓取器重复拼接的正文。后续说明仍应保留。"
    )

    expanded = "这是一个简短结论，后面会用不同措辞展开。后续内容并不重复，应保留。"
    assert collapse_accidental_leading_repeat(expanded) == expanded


def test_followup_corrections_preserve_ids_and_rendered_domains():
    authored = CURATION_DIR / "authored"
    rendered = CURATION_DIR / "full_v2"
    rows = {}
    for source in authored.glob("*.jsonl"):
        if source.name.startswith("_"):
            continue
        items = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        markdown = (rendered / f"{source.stem}.md").read_text(encoding="utf-8")
        assert re.findall(r"原题 ID：`([^`]+)`", markdown) == [item["id"] for item in items]
        for item in items:
            assert item["id"] not in rows
            rows[item["id"]] = (source.stem, item)

    assert len(rows) == 3656
    assert all(rows[qid][0] == "redis" for qid in ("q0411", "q0412", "q0413"))
    assert rows["q0583"][0] == "mysql"
    assert "score < :last_score" in rows["q0583"][1]["answer"]
    assert "默认值是 1" in rows["q0413"][1]["answer"]
    assert "并非“零拷贝”" in rows["q0007"][1]["answer"]
    assert all("<cite" not in item["answer"] for _, item in rows.values())


def test_history_coverage_points_to_published_questions():
    rows = {
        row["id"]: row
        for file in (CURATION_DIR / "authored").glob("[!_]*.jsonl")
        for row in map(json.loads, file.read_text(encoding="utf-8").splitlines())
    }
    history = (CURATION_DIR / "history_coverage.tsv").read_text(encoding="utf-8").splitlines()
    targets = {}
    for line in history[1:]:
        key, status, ids = line.split("\t")
        assert key and key not in targets, key
        assert status in {"保留", "已有", "补充", "新增", "非独立题"}, key
        if status == "非独立题":
            assert ids == "-", key
            targets[key] = set()
            continue
        linked = ids.split(",")
        assert len(linked) == len(set(linked)) and set(linked) <= rows.keys(), key
        targets[key] = set(linked)

    assert len(targets) == 17306
    original = {key for key in targets if re.fullmatch(r"q\d+", key)}
    assert len(original) == 4885
    assert set().union(*targets.values()) == rows.keys()
    assert all(targets[key] == {key} for key in original & rows.keys())
    assert targets["q0102"] == {"q7901"}
    assert targets["q1165"] == {"q1051"}
    assert "共享专家" in rows["q1051"]["answer"]
    assert "激活预算" in rows["q1051"]["answer"]
    assert targets["nov-Q044"] == {"q7044"}
    assert "vsetvli" in rows["q7044"]["answer"]

    for field in ("title", "answer"):
        normalized = {" ".join(row[field].casefold().split()) for row in rows.values()}
        assert len(normalized) == len(rows)
    for qid, item in rows.items():
        assert item["kaodian"].strip() and item["framework"].strip(), qid
        assert item["kaodian"].split() != item["framework"].split(), qid
        assert item["followup"].strip(), qid


def test_audit_corrections_are_replayed_and_merges_are_archived():
    from curate_full_v2 import TOPIC_FIXES, clean_editorial_fields, curate_item
    from reviewed_audit_fixes import HEADING_REPAIRS, MERGED_INTO, OVERRIDES
    from scripts.sync_questions_v2 import historical_titles
    rows = {}
    for file in (CURATION_DIR / "authored").glob("*.jsonl"):
        rows.update((r["id"], r) for r in map(json.loads, file.read_text().splitlines()) if r)
    aliases = historical_titles(CURATION_DIR / "authored")
    for qid, fix in OVERRIDES.items():
        title = TOPIC_FIXES.get(qid, {}).get("title", fix["title"])
        if title != fix["title"]:
            assert fix["title"] in aliases[qid], qid
        assert rows[qid]["title"] == title, qid
        assert curate_item(rows[qid]) == rows[qid], qid
    assert not set(MERGED_INTO) & set(rows)
    assert set(MERGED_INTO.values()) <= set(rows)
    archived = {}
    for file in (CURATION_DIR / "review_archive").glob("*.jsonl"):
        archived.update((r["item"]["id"], r) for r in map(json.loads, file.read_text().splitlines()))
    for source_id, target in MERGED_INTO.items():
        assert archived[source_id]["merged_into"] == target
        assert archived[source_id]["item"]["answer"]
    assert "反向 AllReduce 属于训练问题" in rows["q3108"]["answer"]
    assert "TypeError" in rows["q2061"]["answer"]
    assert "EndpointSlice 控制器" in rows["q0940"]["answer"]
    assert "NotReady" in rows["q0940"]["title"]
    assert "已有 TCP 连接" in rows["q0940"]["answer"]
    assert "EventSource" in rows["q3136"]["answer"]
    assert "WebSocket" in rows["q3136"]["answer"]
    assert "为什么 ChatGPT 用 SSE" not in rows["q3136"]["answer"]
    assert "并不会因此自动删除 scope 属性" in rows["q2483"]["answer"]
    assert "**一、HTTP**" not in rows["q2834"]["answer"]
    for qid, replacements in HEADING_REPAIRS.items():
        for old, new in replacements:
            assert old not in rows[qid]["answer"]
            # Exercise the legacy repair even when a later review rewrote the section.
            legacy = dict(rows[qid], answer=old + "\n\n示例正文。")
            assert new in clean_editorial_fields(legacy)["answer"]
            if qid != "q3136":
                assert new in rows[qid]["answer"]
