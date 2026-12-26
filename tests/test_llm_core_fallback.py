"""Tests for the fallback indicator in stream_llm_with_fallback.

When the selected model fails *before output* and another candidate answers,
a `fallback` event must be emitted so the switch is never masked under the
selected model's name (which is how a misconfigured provider can look like it
works while a different model silently answers).
"""
import json
import asyncio

import pytest

from src import llm_core


def _run_fallback(monkeypatch, per_model):
    """Drive stream_llm_with_fallback with a stubbed stream_llm that returns a
    canned SSE line list per candidate model. Returns the emitted chunks."""
    async def fake_stream(url, model, messages, **kw):
        for ln in per_model(model):
            yield ln
    monkeypatch.setattr(llm_core, "stream_llm", fake_stream)

    async def run():
        out = []
        async for c in llm_core.stream_llm_with_fallback(
            [("u1", "primary", {}), ("u2", "backup", {})], [{"role": "user", "content": "hi"}]
        ):
            out.append(c)
        return out

    return asyncio.run(run())


def test_fallback_emits_indicator_when_primary_fails(monkeypatch):
    def per_model(model):
        if model == "primary":
            return ['event: error\ndata: {"status": 400, "text": "Provider X returned HTTP 400"}\n\n']
        return ['data: {"delta": "hello"}\n\n', "data: [DONE]\n\n"]
    chunks = _run_fallback(monkeypatch, per_model)
    fb = [json.loads(c[6:]) for c in chunks if c.startswith("data: ") and '"fallback"' in c]
    assert fb, f"no fallback event in {chunks}"
    assert fb[0]["type"] == "fallback"
    assert fb[0]["selected_model"] == "primary"
    assert fb[0]["answered_by"] == "backup"
    assert "400" in fb[0]["reason"]
    # the fallback notice must precede the answer content
    order = [i for i, c in enumerate(chunks) if '"fallback"' in c or '"delta": "hello"' in c]
    assert order == sorted(order)
    assert any('"delta": "hello"' in c for c in chunks)


def test_no_fallback_event_when_primary_succeeds(monkeypatch):
    def per_model(model):
        return ['data: {"delta": "ok"}\n\n', "data: [DONE]\n\n"]
    chunks = _run_fallback(monkeypatch, per_model)
    assert not any('"fallback"' in c for c in chunks)


def test_done_only_primary_invokes_fallback(monkeypatch):
    calls = []

    def per_model(model):
        calls.append(model)
        if model == "primary":
            return ["data: [DONE]\n\n"]
        return [
            'data: {"type": "model_actual", "requested_model": "backup", "model": "backup-v2"}\n\n',
            'data: {"delta": "backup answer"}\n\n',
            "data: [DONE]\n\n",
        ]

    chunks = _run_fallback(monkeypatch, per_model)
    assert calls == ["primary", "backup"]
    assert any('"delta": "backup answer"' in c for c in chunks)
    model_idx = next(i for i, c in enumerate(chunks) if '"model_actual"' in c)
    fallback_idx = next(i for i, c in enumerate(chunks) if '"fallback"' in c)
    answer_idx = next(i for i, c in enumerate(chunks) if '"delta": "backup answer"' in c)
    assert fallback_idx < model_idx < answer_idx


def test_usage_then_done_primary_invokes_fallback_and_discards_usage(monkeypatch):
    calls = []

    def per_model(model):
        calls.append(model)
        if model == "primary":
            return [
                'data: {"type": "usage", "data": {"input_tokens": 4, "output_tokens": 0}}\n\n',
                "data: [DONE]\n\n",
            ]
        return ['data: {"delta": "backup answer"}\n\n', "data: [DONE]\n\n"]

    chunks = _run_fallback(monkeypatch, per_model)
    assert calls == ["primary", "backup"]
    assert not any('"type": "usage"' in c for c in chunks)


@pytest.mark.parametrize(
    "output_chunk",
    [
        'data: {"delta": "visible text"}\n\n',
        'data: {"delta": "reasoning", "thinking": true}\n\n',
    ],
)
def test_text_or_reasoning_output_prevents_fallback(monkeypatch, output_chunk):
    calls = []

    def per_model(model):
        calls.append(model)
        return [output_chunk, "data: [DONE]\n\n"]

    chunks = _run_fallback(monkeypatch, per_model)
    assert calls == ["primary"]
    assert output_chunk in chunks
    assert not any('"fallback"' in c for c in chunks)


def test_whitespace_only_delta_prevents_fallback(monkeypatch):
    calls = []
    whitespace = 'data: {"delta": "   "}\n\n'

    def per_model(model):
        calls.append(model)
        return [whitespace, "data: [DONE]\n\n"]

    chunks = _run_fallback(monkeypatch, per_model)
    assert calls == ["primary"]
    assert whitespace in chunks
    assert not any('"fallback"' in c for c in chunks)


def test_completed_tool_call_output_prevents_fallback(monkeypatch):
    calls = []
    tool_calls = 'data: {"type": "tool_calls", "calls": [{"id": "c1", "name": "bash", "arguments": "{}"}]}\n\n'

    def per_model(model):
        calls.append(model)
        return [tool_calls, "data: [DONE]\n\n"]

    chunks = _run_fallback(monkeypatch, per_model)
    assert calls == ["primary"]
    assert tool_calls in chunks
    assert not any('"fallback"' in c for c in chunks)


def test_tool_call_delta_is_forwarded_immediately_and_prevents_fallback(monkeypatch):
    calls = []
    advanced_past_delta = False
    tool_delta = 'data: {"type": "tool_call_delta", "index": 0, "arg_delta": "{\\"path\\":"}\n\n'
    tool_calls = 'data: {"type": "tool_calls", "calls": [{"id": "c1", "name": "write_file", "arguments": "{\\"path\\":\\"x\\"}"}]}\n\n'

    async def fake_stream(url, model, messages, **kw):
        nonlocal advanced_past_delta
        calls.append(model)
        yield tool_delta
        advanced_past_delta = True
        yield tool_calls
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(llm_core, "stream_llm", fake_stream)

    async def run():
        stream = llm_core.stream_llm_with_fallback(
            [("u1", "primary", {}), ("u2", "backup", {})],
            [{"role": "user", "content": "hi"}],
        )
        first = await anext(stream)
        assert first == tool_delta
        assert not advanced_past_delta
        chunks = [first]
        async for chunk in stream:
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(run())
    assert calls == ["primary"]
    assert tool_calls in chunks
    assert not any('"type": "fallback"' in c for c in chunks)


def test_empty_final_candidate_surfaces_terminal_error(monkeypatch):
    calls = []

    def per_model(model):
        calls.append(model)
        if model == "primary":
            return []  # clean EOF without substantive output
        return ["data: [DONE]\n\n"]

    chunks = _run_fallback(monkeypatch, per_model)
    assert calls == ["primary", "backup"]
    errors = [c for c in chunks if c.startswith("event: error")]
    assert len(errors) == 1
    assert "All model candidates returned no substantive output" in errors[0]
    assert '"status": 502' in errors[0]


def test_dedupe_candidates_keeps_first_of_each_route():
    """(url, model) is the route key; later repeats are dropped, order preserved,
    the first tuple (with its headers) kept, malformed entries filtered."""
    cands = [
        ("u1", "m1", {"h": 1}),   # first u1/m1 — kept
        ("u1", "m1", {"h": 2}),   # repeat route — dropped (first headers win)
        ("u2", "m2", {}),         # distinct — kept
        ("u1", "m1", {}),         # repeat again — dropped
        (None, "x", {}),          # malformed (no url) — dropped
        ("u3", "", {}),           # malformed (no model) — dropped
    ]
    assert llm_core._dedupe_candidates(cands) == [("u1", "m1", {"h": 1}), ("u2", "m2", {})]
    assert llm_core._dedupe_candidates([]) == []
    assert llm_core._dedupe_candidates(None) == []


def test_duplicate_route_is_attempted_only_once(monkeypatch):
    """A fallback that repeats the primary's (url, model) must NOT make the chain
    sail back into the same dead route — each distinct route is tried once."""
    calls = []

    async def fake_stream(url, model, messages, **kw):
        calls.append((url, model))
        yield 'event: error\ndata: {"status": 503, "text": "down"}\n\n'

    monkeypatch.setattr(llm_core, "stream_llm", fake_stream)

    async def run():
        out = []
        cands = [("u1", "m1", {}), ("u1", "m1", {}), ("u2", "m2", {})]
        async for c in llm_core.stream_llm_with_fallback(cands, [{"role": "user", "content": "hi"}]):
            out.append(c)
        return out

    asyncio.run(run())
    assert calls == [("u1", "m1"), ("u2", "m2")], f"duplicate route re-attempted: {calls}"


def test_summarize_stream_error():
    assert "400" in llm_core._summarize_stream_error('event: error\ndata: {"status": 400, "text": "nope"}\n\n')
    assert llm_core._summarize_stream_error(None) == "primary model failed"
    assert llm_core._summarize_stream_error("garbage") == "primary model failed"
<<<<<<< ours
=======


def test_all_candidates_fail_terminal_error_leads_with_primary_reason(monkeypatch):
    # Real incident: Anthropic balance exhausted (400) → fallbacks → last one Groq 413.
    # The user saw only the Groq 413; the terminal error must name the primary cause.
    def per_model(model):
        if model == "primary":
            return ['event: error\ndata: {"status": 400, "text": "Your credit balance is too low"}\n\n']
        return ['event: error\ndata: {"status": 413, "text": "Request too large for model gpt-oss-20b"}\n\n']
    chunks = _run_fallback(monkeypatch, per_model)
    errs = [c for c in chunks if c.startswith("event: error")]
    assert len(errs) == 1, chunks
    payload = json.loads(errs[0].split("data: ", 1)[1])
    assert payload["status"] == 400
    assert payload["text"].startswith("primary: HTTP 400: Your credit balance is too low")
    assert "backup" in payload["text"] and "413" in payload["text"]


def test_single_candidate_error_passes_through_unchanged(monkeypatch):
    async def fake_stream(url, model, messages, **kw):
        yield 'event: error\ndata: {"status": 503, "text": "down"}\n\n'
    monkeypatch.setattr(llm_core, "stream_llm", fake_stream)

    async def run():
        return [c async for c in llm_core.stream_llm_with_fallback([("u1", "only", {})], [])]

    out = asyncio.run(run())
    assert out == ['event: error\ndata: {"status": 503, "text": "down"}\n\n']


def test_fallback_candidates_get_clean_messages_and_reply_rule(monkeypatch):
    """2026-10-04: HF router 400'd on DeepSeek's reasoning_content in history, and the
    last fallback answered «Done.» + English reasoning. Fallbacks get the history
    without provider-only fields plus a rule to give the final answer in the user's language."""
    seen = {}

    async def fake_stream(url, model, messages, **kw):
        seen[model] = messages
        if model == "primary":
            yield 'event: error\ndata: {"status": 503, "text": "Cannot reach api.novita.ai"}\n\n'
            return
        yield 'data: {"delta": "ответ"}\n\n'
        yield "data: [DONE]\n\n"
    monkeypatch.setattr(llm_core, "stream_llm", fake_stream)
    history = [{"role": "user", "content": "вопрос"},
               {"role": "assistant", "content": "", "reasoning_content": "thinking…", "tool_calls": []}]

    async def run():
        return [c async for c in llm_core.stream_llm_with_fallback(
            [("u1", "primary", {}), ("u2", "backup", {})], history)]

    asyncio.run(run())
    assert seen["primary"] is history                      # primary gets the original, untouched
    assert "reasoning_content" in history[1]
    backup = seen["backup"]
    assert all("reasoning_content" not in m for m in backup)
    assert backup[1]["tool_calls"] == []                    # other fields kept
    assert backup[-1]["role"] == "system" and "итоговый ответ" in backup[-1]["content"]


def test_foreground_policy_falls_back_on_402_payment_required(monkeypatch):
    """Fork 2026-10-14: an empty provider balance (polza.ai 402) must hand the turn to the next
    route of the same model, under the strict foreground policy statuses."""
    from src.foreground_model_routing import FOREGROUND_AVAILABILITY_STATUSES

    def per_model(model):
        if model == "primary":
            return ['event: error\ndata: {"status": 402, "error": "Insufficient balance"}\n\n']
        return ['data: {"delta": "hello"}\n\n', "data: [DONE]\n\n"]
    chunks = _run_fallback(monkeypatch, per_model, fallback_statuses=FOREGROUND_AVAILABILITY_STATUSES)
    assert any('"hello"' in c for c in chunks), chunks
    assert not any(c.startswith("event: error") for c in chunks), chunks


def test_foreground_policy_still_strict_on_401(monkeypatch):
    from src.foreground_model_routing import FOREGROUND_AVAILABILITY_STATUSES

    def per_model(model):
        if model == "primary":
            return ['event: error\ndata: {"status": 401, "error": "invalid key"}\n\n']
        return ['data: {"delta": "hello"}\n\n', "data: [DONE]\n\n"]
    chunks = _run_fallback(monkeypatch, per_model, fallback_statuses=FOREGROUND_AVAILABILITY_STATUSES)
    assert any(c.startswith("event: error") for c in chunks), chunks
    assert not any('"hello"' in c for c in chunks), chunks


@pytest.mark.parametrize("error", [
    "Недостаточно средств. Требуется: 1.00 ₽, доступно: 0.94 ₽ (баланс: 0.94 ₽, "
    "зарезервировано: 0.00 ₽). Пожалуйста, пополните баланс.",
    {"status": 400, "message": "Недостаточно средств. Пожалуйста, пополните баланс."},
    {"code": "INSUFFICIENT_BALANCE", "message": "balance too low"},
])
def test_provider_empty_balance_is_payment_required(error):
    # polza.ai sends this inside a 200 stream with status 400; it must become
    # 402 so foreground fallback moves to the same model on the next route.
    assert llm_core._provider_stream_error_status(error) == 402


def test_provider_plain_bad_request_text_stays_400():
    assert llm_core._provider_stream_error_status("Неверный запрос: bad request") == 400


_POLZA_EMPTY_BALANCE = (
    "Недостаточно средств. Требуется: 1.00 ₽, доступно: 0.94 ₽ (баланс: 0.94 ₽, "
    "зарезервировано: 0.00 ₽). Пожалуйста, пополните баланс."
)


@pytest.mark.parametrize("error, expected", [
    ({"error": "Недостаточно средств"}, 402),
    ({"status": 400, "error": "invalid_request", "message": "bad request"}, 400),
    ({"code": "invalid_api_key", "message": "check your account balance page"}, 401),
])
def test_provider_balance_markers_scan_error_field_without_false_positives(error, expected):
    assert llm_core._provider_stream_error_status(error) == expected


def test_polza_empty_balance_in_200_stream_falls_back_to_next_route(monkeypatch):
    """End to end: polza's in-stream balance event, as the adapter turns it into an
    error chunk, must hand the turn to the same model on the next route."""
    from src.foreground_model_routing import FOREGROUND_AVAILABILITY_STATUSES

    polza_chunks = _run_provider_stream(
        monkeypatch,
        "https://polza.ai/api/v1/chat/completions",
        ["data: " + json.dumps({"error": _POLZA_EMPTY_BALANCE, "status": 400})],
    )
    assert json.loads(polza_chunks[0].split("data: ", 1)[1])["status"] == 402

    def per_model(model):
        if model == "primary":
            return polza_chunks
        return ['data: {"delta": "hello"}\n\n', "data: [DONE]\n\n"]
    chunks = _run_fallback(monkeypatch, per_model, fallback_statuses=FOREGROUND_AVAILABILITY_STATUSES)
    assert any('"hello"' in c for c in chunks), chunks
    assert not any(c.startswith("event: error") for c in chunks), chunks


class _HttpErrorResponse(_ProviderResponse):
    def __init__(self, status_code, body):
        super().__init__([])
        self.status_code = status_code
        self._body = body

    async def aread(self):
        return self._body.encode()


class _HttpErrorClient:
    def __init__(self, status_code, body):
        self._resp = _HttpErrorResponse(status_code, body)

    def stream(self, method, url, **kwargs):
        resp = self._resp

        class _Ctx:
            async def __aenter__(self):
                return resp

            async def __aexit__(self, *args):
                return False
        return _Ctx()


@pytest.mark.parametrize("url", [
    "https://polza.ai/api/v1/chat/completions",
    "http://localhost:11434/api/chat",
    "https://api.anthropic.com/v1/messages",
    "https://chatgpt.com/backend-api/codex/responses",
])
@pytest.mark.parametrize("http_status, body, expected", [
    # json.dumps escapes the Cyrillic — the classifier must decode before matching.
    (400, json.dumps({"error": _POLZA_EMPTY_BALANCE, "status": 400}), 402),
    (403, json.dumps({"error": {"message": "Insufficient balance"}}), 402),
    (400, json.dumps({"error": {"message": "bad request: unknown field"}}), 400),
    (401, json.dumps({"error": _POLZA_EMPTY_BALANCE}), 401),
])
def test_http_error_status_with_balance_body_becomes_402(monkeypatch, url, http_status, body, expected):
    monkeypatch.setattr(llm_core, "_get_http_client", lambda: _HttpErrorClient(http_status, body))
    monkeypatch.setattr(llm_core, "_is_host_dead", lambda url: False)
    monkeypatch.setattr(llm_core, "_clear_host_dead", lambda *args, **kwargs: None)
    monkeypatch.setattr(llm_core, "note_model_activity", lambda *args, **kwargs: None)

    async def run():
        return [
            chunk
            async for chunk in llm_core._stream_llm_inner(
                url,
                "configured-model",
                [{"role": "user", "content": "hi"}],
                headers={"Authorization": "Bearer test"},
            )
        ]

    chunks = asyncio.run(run())
    errors = [c for c in chunks if c.startswith("event: error")]
    assert errors, chunks
    assert json.loads(errors[0].split("data: ", 1)[1])["status"] == expected


@pytest.mark.parametrize("http_status, body, expected", [
    (400, json.dumps({"error": _POLZA_EMPTY_BALANCE, "status": 400}), 402),
    (400, json.dumps({"error": {"message": "bad request"}}), 400),
])
def test_non_stream_http_error_with_balance_body_raises_402(monkeypatch, http_status, body, expected):
    class _Resp:
        status_code = http_status
        is_success = False
        text = body
        headers = {}

        def json(self):
            return json.loads(body)

    async def fake_post(*a, **k):
        return _Resp()
    monkeypatch.setattr(llm_core, "httpx_post_kimi_aware_async", fake_post)
    monkeypatch.setattr(llm_core, "note_model_activity", lambda *args, **kwargs: None)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(llm_core.llm_call_async(
            "https://polza.ai/api/v1/chat/completions",
            "deepseek/deepseek-v4.1-flash",
            [{"role": "user", "content": "balance-test-unique"}],
            max_retries=1,
        ))
    assert exc.value.status_code == expected


# Fork 2026-10-30: polza's «malformed tool call» 400 is a failed route (DeepSeek emitted raw DSML), not a bad request.
_POLZA_BAD_TOOL_CALL = "Провайдер вернул некорректный вызов инструмента. Повторите запрос или выберите другую модель."


@pytest.mark.parametrize("error", [
    _POLZA_BAD_TOOL_CALL,
    {"status": 400, "error": _POLZA_BAD_TOOL_CALL},
    {"status": 400, "message": _POLZA_BAD_TOOL_CALL},
])
def test_polza_malformed_tool_call_is_a_route_failure(error):
    assert llm_core._provider_stream_error_status(error) == 502


def test_polza_malformed_tool_call_http_400_body_becomes_502():
    assert llm_core._upstream_http_error_status(400, json.dumps({"error": _POLZA_BAD_TOOL_CALL, "status": 400})) == 502
    # other 400s and other codes are untouched
    assert llm_core._upstream_http_error_status(400, json.dumps({"error": "bad request: unknown field"})) == 400
    assert llm_core._upstream_http_error_status(401, json.dumps({"error": _POLZA_BAD_TOOL_CALL})) == 401


def test_polza_malformed_tool_call_in_stream_falls_back_to_next_route(monkeypatch):
    from src.foreground_model_routing import FOREGROUND_AVAILABILITY_STATUSES

    polza_chunks = _run_provider_stream(
        monkeypatch,
        "https://polza.ai/api/v1/chat/completions",
        ["data: " + json.dumps({"error": _POLZA_BAD_TOOL_CALL, "status": 400})],
    )
    assert json.loads(polza_chunks[0].split("data: ", 1)[1])["status"] == 502

    def per_model(model):
        if model == "primary":
            return polza_chunks
        return ['data: {"delta": "hello"}\n\n', "data: [DONE]\n\n"]
    chunks = _run_fallback(monkeypatch, per_model, fallback_statuses=FOREGROUND_AVAILABILITY_STATUSES)
    assert any('"hello"' in c for c in chunks), chunks
    assert not any(c.startswith("event: error") for c in chunks), chunks
>>>>>>> theirs
