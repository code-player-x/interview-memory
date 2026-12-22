"""OpenAI deduplication runs against fake HTTP responses and temporary inputs only."""
import base64
import json
import struct

import httpx
import pytest

import openai_dedup_report as dedup


def record(identifier, text):
    return {"id": identifier, "text": text, "sources": ["https://example.com/source"]}


def make_api(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return dedup.OpenAIClient(
        api_key="sk-test-do-not-log", base_url="https://api.example.com/v1",
        model="test-chat", embedding_model="test-embedding", retries=0, client=client,
    )


def embedding_response(payload):
    return httpx.Response(200, json={"data": [
        {"index": index, "embedding": [1.0, 0.05 * index]}
        for index, _ in enumerate(payload["input"])
    ]})


def chat_response(relation, matched_id, reason="Compare the actual knowledge tested."):
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
        "relation": relation, "matched_id": matched_id, "reason": reason,
    })}}]})


@pytest.mark.parametrize("configured_model, expected_model", [
    (None, "gpt-6.2-sol"), ("gpt-6.1-sol", "gpt-6.1-sol"),
    ("gpt-4.1-mini", "gpt-4.1-mini"),
])
def test_judge_model_configuration_is_compatible_with_sol_reasoning(monkeypatch, configured_model, expected_model):
    monkeypatch.delenv("OPENAI_DEDUP_MODEL", raising=False)
    if configured_model is not None:
        monkeypatch.setenv("OPENAI_DEDUP_MODEL", configured_model)
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return chat_response("distinct", None)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    api = dedup.OpenAIClient(api_key="sk-test-only", client=client)
    assert api.judge("What is KV Cache?", [record("baseline:1", "What is tensor parallelism?")])["relation"] == "distinct"
    payload = requests[0]
    assert payload["model"] == expected_model
    assert "temperature" not in payload
    if expected_model.startswith(("gpt-6.2-sol", "gpt-6.1-sol")):
        assert payload["reasoning_effort"] == "low"
    else:
        assert "reasoning_effort" not in payload


@pytest.mark.parametrize("texts, expected_batches", [
    (["short question"] * 129, [128, 1]),
    (["题" * 4000] * 21, [20, 1]),
])
def test_embedding_batches_respect_record_count_and_utf8_budget(texts, expected_batches):
    batches = []

    def handler(request):
        payload = json.loads(request.content)
        batch = payload["input"]
        batches.append(batch)
        assert len(batch) <= 128
        assert sum(len(text.encode("utf-8")) for text in batch) <= 240000
        return embedding_response(payload)

    vectors = make_api(handler).embed(texts)
    assert [len(batch) for batch in batches] == expected_batches
    assert len(vectors) == len(texts)


def test_embedding_base64_transfer_preserves_dimensions_order_and_values():
    def handler(request):
        payload = json.loads(request.content)
        assert payload["encoding_format"] == "base64"
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": base64.b64encode(struct.pack("<2f", 0, 5)).decode("ascii")},
            {"index": 0, "embedding": base64.b64encode(struct.pack("<2f", 3, 4)).decode("ascii")},
        ]})

    vectors = make_api(handler).embed(["first question", "second question"])
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[1] == pytest.approx([0.0, 1.0])


@pytest.mark.parametrize("encoded", [
    "!invalid base64!", "", base64.b64encode(b"\x01\x02").decode("ascii"),
    base64.b64encode(struct.pack("<2f", float("nan"), 1)).decode("ascii"),
])
def test_invalid_base64_embeddings_are_rejected(encoded):
    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": encoded}]})

    with pytest.raises(dedup.OpenAIError):
        make_api(handler).embed(["question"])


def test_semantic_report_preserves_sources_and_distinguishes_complementary_questions(tmp_path):
    source = tmp_path / "candidates.jsonl"
    baseline = tmp_path / "bank.json"
    source.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in [
        {"question": "缓存 K/V 如何减少逐 token 解码时的重复计算？", "sources": ["https://example.com/a"]},
        {"question": "如何计算 KV Cache 的显存占用？", "sources": ["https://example.com/b"]},
    ]), encoding="utf-8")
    baseline.write_text(json.dumps({"items": [
        {"id": "q1", "content": "KV Cache 为什么能加速自回归生成？"},
    ]}, ensure_ascii=False), encoding="utf-8")
    before = {path: path.read_bytes() for path in (source, baseline)}
    questions = dedup.load_records(source)
    old = dedup.load_records(baseline, prefix="baseline")
    outcomes = iter(("duplicate", "complementary"))
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append((request.url.path, payload))
        if request.url.path.endswith("/embeddings"):
            return embedding_response(payload)
        assert payload["response_format"]["type"] == "json_schema"
        return chat_response(next(outcomes), old[0]["id"])

    report = dedup.generate_report(questions, old, make_api(handler))
    output = tmp_path / "openai_dedup_report.json"
    dedup.write_report(report, output, protected_paths=(source, baseline))

    assert [row["relation"] for row in report["results"]] == ["duplicate", "complementary"]
    assert report["results"][0]["matched_id"] == old[0]["id"]
    assert report["results"][0]["sources"] == ["https://example.com/a"]
    assert report["results"][1]["sources"] == ["https://example.com/b"]
    assert all(path.read_bytes() == content for path, content in before.items())
    assert json.loads(output.read_text("utf-8")) == report
    assert "sk-test-do-not-log" not in output.read_text("utf-8")
    assert sum(path.endswith("/chat/completions") for path, _ in requests) == 2


def test_new_questions_are_also_compared_with_previous_questions_in_same_batch():
    questions = [record("input:1", "KV Cache 为何能加速解码？"),
                 record("input:2", "缓存 K/V 为什么可以降低逐 token 生成的计算量？")]
    chats = []

    def handler(request):
        payload = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            return embedding_response(payload)
        chats.append(payload)
        assert "input:1" in json.dumps(payload)
        return chat_response("duplicate", "input:1")

    report = dedup.generate_report(questions, [], make_api(handler))
    assert report["results"][1]["relation"] == "duplicate"
    assert report["results"][1]["matched_id"] == "input:1"
    assert len(chats) == 1


@pytest.mark.parametrize("response", [
    chat_response("duplicate", "invented-id"),
    httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "not json"}}]}),
    httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"refusal": "Cannot compare."}}]}),
    httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}),
    httpx.Response(200, json={"choices": [None]}),
    httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": []}]}),
    chat_response(["duplicate"], "baseline:1"),
    httpx.Response(429, json={"error": {"message": "secret sk-test-do-not-log"}}),
    httpx.Response(500, content=b"upstream private diagnostic sk-test-do-not-log"),
])
def test_failed_judgment_is_uncertain_and_does_not_leak_service_error(response):
    def handler(request):
        if request.url.path.endswith("/embeddings"):
            return embedding_response(json.loads(request.content))
        return response

    report = dedup.generate_report(
        [record("input:1", "缓存 K/V 为什么能减少重复计算？")],
        [record("baseline:1", "KV Cache 的加速原理是什么？")], make_api(handler),
    )
    assert report["results"][0]["relation"] == "uncertain"
    rendered = json.dumps(report)
    assert "sk-test-do-not-log" not in rendered
    assert "private diagnostic" not in rendered


@pytest.mark.parametrize("vectors", [
    [[1, 0], [1, 0, 0]],
    [[1, 0], [float("nan"), 1]],
    [[1, 0], [0, 0]],
])
def test_embedding_payload_validation_rejects_unusable_vectors(vectors):
    def handler(request):
        return httpx.Response(200, content=json.dumps({"data": [
            {"index": index, "embedding": vector} for index, vector in enumerate(vectors)
        ]}).encode())

    with pytest.raises(dedup.OpenAIError):
        make_api(handler).embed(["question one", "question two"])


def test_embedding_service_failure_cannot_classify_questions_as_new():
    report = dedup.generate_report(
        [record("input:1", "缓存 K/V 如何提高解码速度？")],
        [record("baseline:1", "KV Cache 的加速原理？")],
        make_api(lambda request: httpx.Response(503, content=b"private error")),
    )
    assert report["results"][0]["relation"] == "uncertain"


def test_malformed_optional_usage_does_not_discard_a_valid_judgment():
    def handler(request):
        if request.url.path.endswith("/embeddings"):
            return embedding_response(json.loads(request.content))
        payload = json.loads(chat_response("duplicate", "baseline:1").content)
        payload["usage"] = "unavailable"
        return httpx.Response(200, json=payload)

    report = dedup.generate_report(
        [record("input:1", "缓存 K/V 如何减少重复计算？")],
        [record("baseline:1", "KV Cache 的加速原理？")], make_api(handler),
    )
    assert report["results"][0]["relation"] == "duplicate"


def test_missing_api_key_fails_before_network(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises((ValueError, dedup.OpenAIError), match="OPENAI_API_KEY"):
        dedup.OpenAIClient()


def test_report_cannot_overwrite_input_even_through_a_relative_alias(tmp_path, monkeypatch):
    source = tmp_path / "source_dedup_report.json"
    source.write_text('[{"question":"keep me"}]', encoding="utf-8")
    before = source.read_bytes()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        dedup.write_report({"results": []}, tmp_path / "." / "source_dedup_report.json", protected_paths=(source,))
    assert source.read_bytes() == before


def test_max_questions_explicitly_reports_partial_processing():
    questions = [record("input:1", "same question"), record("input:2", "same question")]
    report = dedup.generate_report(questions, [record("baseline:1", "same question")],
                                   make_api(lambda request: pytest.fail("Exact match needs no API call")),
                                   max_questions=1)
    assert len(report["results"]) == 1
    assert report["results"][0]["relation"] == "duplicate"
    assert report["summary"]["input_count"] == 2
    assert report["summary"]["processed_count"] == 1
    assert report["summary"]["skipped_count"] == 1
    assert report["summary"]["truncated"] is True


@pytest.mark.parametrize("new_question, old_question", [
    ("C++ 的引用如何实现？", "C 的引用如何实现？"),
    ("Python 中 'A' == 'a' 的结果是什么？", "Python 中 'a' == 'a' 的结果是什么？"),
    ("Python 中 'a  b' == 'a b' 的结果是什么？", "Python 中 'a b' == 'a b' 的结果是什么？"),
])
def test_exact_matching_preserves_technical_symbols_and_string_literals(new_question, old_question):
    questions = [record("input:1", new_question)]
    baseline = [record("baseline:1", old_question)]

    def handler(request):
        if request.url.path.endswith("/embeddings"):
            return embedding_response(json.loads(request.content))
        return chat_response("distinct", None, "Different programming languages.")

    report = dedup.generate_report(questions, baseline, make_api(handler))
    assert report["results"][0]["relation"] == "distinct"
    assert report["results"][0]["method"] != "exact"


@pytest.mark.parametrize("valid_judgment, expected_exit, relation", [
    (True, 0, "duplicate"), (False, 1, "uncertain"),
])
def test_cli_loads_inputs_calls_api_and_writes_report_only(
        tmp_path, monkeypatch, valid_judgment, expected_exit, relation):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-do-not-log")
    source = tmp_path / "new.jsonl"
    baseline = tmp_path / "old.json"
    report_path = tmp_path / "report.json"
    source.write_text(json.dumps({"question": "缓存 K/V 如何减少重复计算？"}), encoding="utf-8")
    baseline.write_text(json.dumps({"items": [{"id": "q01", "content": "KV Cache 如何加速生成？"}]}),
                        encoding="utf-8")
    before = {path: path.read_bytes() for path in (source, baseline)}

    def handler(request):
        if request.url.path.endswith("/embeddings"):
            return embedding_response(json.loads(request.content))
        return (chat_response("duplicate", "baseline:1") if valid_judgment else
                httpx.Response(200, json={"choices": []}))

    api = make_api(handler)
    monkeypatch.setattr(dedup, "OpenAIClient", lambda **kwargs: api)
    exit_code = dedup.main(["--input", str(source), "--baseline", str(baseline),
                            "--report", str(report_path)])
    assert exit_code == expected_exit
    report = json.loads(report_path.read_text("utf-8"))
    assert report["schema_version"] == 1
    assert report["mode"] == "report_only"
    assert report["results"][0]["relation"] == relation
    assert report["summary"]["failed_count"] == int(not valid_judgment)
    assert all(path.read_bytes() == content for path, content in before.items())


def test_cli_refuses_self_comparison_without_making_api_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-do-not-log")
    source = tmp_path / "questions.json"
    source.write_text('[{"question":"Do not compare this question to itself"}]', encoding="utf-8")
    before = source.read_bytes()
    report_path = tmp_path / "openai_dedup_report.json"
    monkeypatch.setattr(dedup, "OpenAIClient", lambda **kwargs: pytest.fail("Must reject before API setup"))
    assert dedup.main(["--input", str(source), "--baseline", str(source),
                       "--report", str(report_path)]) == 2
    assert not report_path.exists()
    assert source.read_bytes() == before


def test_cli_skips_empty_legacy_baseline_placeholder_and_reports_count(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-do-not-log")
    source, baseline, output = (tmp_path / name for name in ("new.json", "bank.json", "report.json"))
    source.write_text(json.dumps([{"question": "缓存 K/V 如何减少重复计算？"}]), encoding="utf-8")
    baseline.write_text(json.dumps({"items": [
        {"id": "empty-placeholder", "content": "  "},
        {"id": "q01", "content": "KV Cache 如何加速生成？"},
    ]}), encoding="utf-8")
    before = baseline.read_bytes()

    def handler(request):
        if request.url.path.endswith("/embeddings"):
            return embedding_response(json.loads(request.content))
        return chat_response("duplicate", "baseline:2")

    api = make_api(handler)
    monkeypatch.setattr(dedup, "OpenAIClient", lambda **kwargs: api)
    assert dedup.main(["--input", str(source), "--baseline", str(baseline), "--report", str(output)]) == 0
    report = json.loads(output.read_text("utf-8"))
    assert report["summary"]["baseline_count"] == 1
    assert report["summary"]["baseline_skipped_count"] == 1
    assert report["results"][0]["matched_id"] == "baseline:2"
    assert baseline.read_bytes() == before


def test_empty_input_question_is_still_rejected(tmp_path):
    source = tmp_path / "new.json"
    source.write_text('[{"question":"  "}]', encoding="utf-8")
    with pytest.raises(ValueError):
        dedup.load_records(source)


