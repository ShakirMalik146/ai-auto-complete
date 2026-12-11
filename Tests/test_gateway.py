def test_parse_fim_splits_prefix_and_suffix(gw):
    prompt = "<fim_prefix>def add(a, b):\n    <fim_suffix>\n\nprint(add(1, 2))"
    prefix, suffix = gw.parse_fim_prompt(prompt, "")

    assert prefix == "def add(a, b):\n    "
    assert suffix == "\n\nprint(add(1, 2))"


def test_parse_fim_ignores_everything_after_middle(gw):
    prefix, suffix = gw.parse_fim_prompt("<fim_prefix>if x:<fim_suffix>y<fim_middle>garbage", "")

    assert prefix == "if x:"
    assert suffix == "y"


def test_parse_fim_keeps_plain_prompt_and_given_suffix(gw):
    prefix, suffix = gw.parse_fim_prompt("print(", ")")

    assert prefix == "print("
    assert suffix == ")"


def test_trim_context_keeps_the_end_of_the_prefix(gw, monkeypatch):
    monkeypatch.setattr(gw, "PREFIX_CHARS", 10)
    monkeypatch.setattr(gw, "SUFFIX_CHARS", 5)

    prefix, suffix = gw.trim_context("a" * 100 + "END", "START" + "b" * 100)

    assert prefix == "a" * 7 + "END"
    assert suffix == "START"


def test_clean_completion_strips_fences_but_keeps_indent(gw):
    raw = "```python\ndef add(a, b):\n    return a + b\n```"

    assert gw.clean_completion(raw) == "def add(a, b):\n    return a + b"
    assert gw.clean_completion("    return 1") == "    return 1"


def test_detect_language_prefers_the_editor_hint(gw):
    assert gw.detect_language("const x = 1", "typescript") == "typescript"
    assert gw.detect_language("def add(a, b):", "") == "python"
    assert gw.detect_language("const x = 1", "") == ""


def test_cache_returns_none_before_putting(gw):
    assert gw.cache_get(gw.cache_key("p", "s", 32, 0.2)) is None


def test_cache_round_trip(gw):
    key = gw.cache_key("p", "s", 32, 0.2)
    gw.cache_put(key, "done")

    assert gw.cache_get(key) == "done"


def test_cache_expires_after_ttl(gw, monkeypatch):
    key = gw.cache_key("p", "s", 32, 0.2)
    gw.cache_put(key, "done")
    monkeypatch.setattr(gw, "CACHE_TTL_SECONDS", -1)

    assert gw.cache_get(key) is None


def test_cache_evicts_the_oldest_entry(gw, monkeypatch):
    monkeypatch.setattr(gw, "CACHE_MAX_ITEMS", 3)

    for i in range(3):
        gw.cache_put(gw.cache_key(str(i), "", 1, 0.0), f"v{i}")
    gw.cache_put(gw.cache_key("3", "", 1, 0.0), "v3")

    assert gw.cache_get(gw.cache_key("0", "", 1, 0.0)) is None
    assert gw.cache_get(gw.cache_key("3", "", 1, 0.0)) == "v3"


def test_gemini_prompt_puts_context_before_the_cursor(gw):
    with_context = gw.build_gemini_prompt("def f(", ")", "app/x.py\nreturn 1")
    without = gw.build_gemini_prompt("def f(", ")")

    assert "<repo_context>" in with_context
    assert with_context.index("<repo_context>") < with_context.index("<before_cursor>")
    assert "<repo_context>" not in without


def test_health_reports_the_active_provider(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["provider"] == "mock"
    assert body["rag"] is False


def test_completion_endpoint_returns_mock_text(client):
    res = client.post("/v1/completion", json={"prefix": "def add(a, b):\n    return ", "language": "python"})

    assert res.status_code == 200
    assert res.json()["completion"] == "pass"
    assert res.headers["x-cache"] == "miss"


def test_completion_is_cached_on_the_second_call(client):
    body = {"prefix": "def add(a, b):\n    return ", "language": "python"}

    first = client.post("/v1/completion", json=body)
    second = client.post("/v1/completion", json=body)

    assert second.json()["cached"] is True
    assert second.headers["x-cache"] == "hit"
    assert second.json()["completion"] == first.json()["completion"]


def test_openai_endpoint_parses_fim_before_generating(client):
    prompt = "<fim_prefix>def add(a, b):\n    return <fim_suffix><fim_middle>"
    res = client.post("/v1/completions", json={"model": "gw", "prompt": prompt, "max_tokens": 16})

    assert res.status_code == 200
    assert res.json()["choices"][0]["text"] == "pass"


def test_index_endpoint_rejects_a_missing_folder(client):
    res = client.post("/v1/index", json={"path": "W:\\definitely-not-here"})

    assert res.status_code == 400