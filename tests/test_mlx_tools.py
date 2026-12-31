"""Unit tests for the MLX backend's tool-calling / reasoning split and sampling defaults
(mlx_server.py). Uses a stub tokenizer carrying the same marker attributes mlx_lm's
TokenizerWrapper exposes, so no model is loaded."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mlx_lm")

from secllm.backends import mlx_server  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]


class _MarkerTokenizer:
    has_thinking = True
    think_start = "<think>"
    think_end = "</think>"
    has_tool_calling = True
    tool_call_start = "<tool_call>"
    tool_call_end = "</tool_call>"

    def __init__(self, prompt_opens_think: bool = False):
        self._opens = prompt_opens_think

    def rfind_think_start(self, ids):
        return 5 if self._opens else -1

    def rfind_think_end(self, ids):
        return -1

    @staticmethod
    def tool_parser(text, tools):
        name, _, args = text.partition("|")
        if not name:
            raise ValueError("empty tool call")
        return {"name": name, "arguments": json.loads(args or "{}")}


def _run(splitter, chunks):
    out = []
    for c in chunks:
        out += splitter.feed(c)
    out += splitter.feed("", final=True)
    merged: dict[str, str] = {}
    for kind, text in out:
        merged[kind] = merged.get(kind, "") + text
    return merged


def test_splitter_separates_reasoning_content_and_tool_calls():
    sp = mlx_server._OutputSplitter(_MarkerTokenizer(), [0], TOOLS)
    got = _run(sp, ['<think>plan it</think>Reading.<tool_call>read_file|{"path": "a.py"}</tool_call>'])
    assert got == {"reasoning_content": "plan it", "content": "Reading."}
    assert sp.tool_texts == ['read_file|{"path": "a.py"}']


def test_splitter_handles_markers_split_across_chunks():
    sp = mlx_server._OutputSplitter(_MarkerTokenizer(), [0], TOOLS)
    chunks = ["<thi", "nk>x</th", "ink>ok<tool", "_call>read_file|{}</tool_", "call>"]
    got = _run(sp, chunks)
    assert got == {"reasoning_content": "x", "content": "ok"}
    assert sp.tool_texts == ["read_file|{}"]


def test_splitter_starts_in_reasoning_when_prompt_opened_think():
    sp = mlx_server._OutputSplitter(_MarkerTokenizer(prompt_opens_think=True), [0], None)
    got = _run(sp, ["thinking</think>answer"])
    assert got == {"reasoning_content": "thinking", "content": "answer"}


def test_splitter_leaves_tool_markup_as_content_without_tools():
    sp = mlx_server._OutputSplitter(_MarkerTokenizer(), [0], None)
    got = _run(sp, ["<tool_call>read_file|{}</tool_call>"])
    assert got == {"content": "<tool_call>read_file|{}</tool_call>"}
    assert sp.tool_texts == []


def test_parse_tool_calls_formats_openai_and_drops_unparseable():
    calls = mlx_server._parse_tool_calls(
        _MarkerTokenizer(), ['read_file|{"path": "a.py"}', ""], TOOLS)
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "a.py"}


def test_prompt_from_request_decodes_string_tool_arguments():
    req = {"messages": [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]}]}
    msgs = mlx_server._prompt_from_request(req)
    assert msgs[0]["content"] == ""
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
    assert isinstance(req["messages"][0]["tool_calls"][0]["function"]["arguments"], str)


def test_generate_applies_sampling_defaults_with_request_override(monkeypatch):
    calls = {}
    monkeypatch.setattr(mlx_server, "make_sampler", lambda **kw: calls.setdefault("sampler", kw))
    monkeypatch.setattr(mlx_server, "make_logits_processors",
                        lambda **kw: calls.setdefault("penalties", kw))
    monkeypatch.setattr(mlx_server, "stream_generate", lambda *a, **k: iter([]))
    list(mlx_server._generate(
        model=None, tokenizer=None, ids=[0], prompt_tokens=1,
        req={"temperature": 0.2}, max_context=0,
        defaults={"temperature": 1.0, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.1},
    ))
    assert calls["sampler"] == {"temp": 0.2, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    assert calls["penalties"] == {"repetition_penalty": 1.1}


def test_generate_without_sampling_params_uses_mlx_default(monkeypatch):
    seen = {}
    monkeypatch.setattr(mlx_server, "stream_generate",
                        lambda *a, **k: (seen.update(k), iter([]))[1])
    list(mlx_server._generate(model=None, tokenizer=None, ids=[0], prompt_tokens=1,
                              req={}, max_context=0))
    assert "sampler" not in seen and "logits_processors" not in seen


def test_generate_honors_max_completion_tokens_and_a_reasoning_sized_default(monkeypatch):
    seen = []
    monkeypatch.setattr(mlx_server, "stream_generate", lambda *a, **k: (seen.append(k["max_tokens"]), iter([]))[1])
    list(mlx_server._generate(model=None, tokenizer=None, ids=[0], prompt_tokens=1,
                              req={"max_completion_tokens": 9000}, max_context=0))
    list(mlx_server._generate(model=None, tokenizer=None, ids=[0], prompt_tokens=1, req={}, max_context=0))
    assert seen == [9000, mlx_server.DEFAULT_MAX_TOKENS]
    assert mlx_server.DEFAULT_MAX_TOKENS >= 16384


def test_main_thread_runner_runs_submitted_jobs_serially_on_its_own_thread():
    import threading
    import time as _time

    runner = mlx_server._MainThreadRunner()
    main_ident = threading.get_ident()
    seen, active, overlap = [], [0], []

    def job(i):
        def run():
            active[0] += 1
            overlap.append(active[0])
            seen.append((i, threading.get_ident()))
            _time.sleep(0.02)
            active[0] -= 1
        return run

    threads = [threading.Thread(target=runner.submit, args=(job(i),)) for i in range(4)]
    for t in threads:
        t.start()
    handled = 0
    deadline = _time.time() + 5
    while handled < 4 and _time.time() < deadline:
        handled += runner.run_once(timeout=0.5)
    for t in threads:
        t.join(timeout=2)
    assert handled == 4
    assert all(ident == main_ident for _, ident in seen), "jobs ran on the runner's thread"
    assert max(overlap) == 1, "jobs never overlap"


def test_main_thread_runner_survives_a_failing_job():
    import threading

    runner = mlx_server._MainThreadRunner()
    t = threading.Thread(target=runner.submit, args=(lambda: 1 / 0,))
    t.start()
    assert runner.run_once(timeout=2) is True
    t.join(timeout=2)
    assert not t.is_alive(), "the submitter is released even when its job raises"


class _BudgetTokenizer:
    """Token ids: 1 = "</think>", 2 = "\\n\\n", 3 = "Stop."; encode maps text to those ids."""
    has_thinking = True
    think_end = "</think>"
    _think_end_tokens = (1,)

    @staticmethod
    def encode(text, add_special_tokens=False):
        return [2, 3] if text == "\n\nStop." else [9]


def _forced_tokens(budget, tokens, steps):
    """Run the budget's processor for ``steps`` steps on uniform logits; the argmax of each is the
    token it forced, or None where it left the model free."""
    import mlx.core as mx
    out = []
    for _ in range(steps):
        logits = mx.zeros((1, 16))
        got = budget.processor(mx.array(tokens), logits)
        out.append(int(mx.argmax(got, axis=-1).item()) if bool(mx.isinf(got).any().item()) else None)
    return out


def test_reasoning_budget_closes_thinking_with_its_message_once_spent():
    budget = mlx_server._ReasoningBudget(_BudgetTokenizer(), budget=3, message="Stop.")
    for _ in range(2):
        budget.observe(True)
    assert _forced_tokens(budget, [5, 6], 1) == [None], "under budget: nothing forced"
    budget.observe(True)  # the 3rd reasoning token spends it
    assert budget.fired
    assert _forced_tokens(budget, [5, 6, 7], 4) == [2, 3, 1, None]
    budget.observe(False)
    assert budget.reasoning_tokens == 3


def test_reasoning_budget_forces_nothing_when_the_model_just_closed_thinking_itself():
    budget = mlx_server._ReasoningBudget(_BudgetTokenizer(), budget=1, message="Stop.")
    budget.observe(True)
    assert _forced_tokens(budget, [5, 1], 2) == [None, None]  # last token is already </think>


def test_reasoning_budget_minus_one_or_no_thinking_never_forces():
    unlimited = mlx_server._ReasoningBudget(_BudgetTokenizer(), budget=-1, message="Stop.")
    for _ in range(50):
        unlimited.observe(True)
    assert not unlimited.fired and unlimited.reasoning_tokens == 50
    plain = _BudgetTokenizer()
    plain.has_thinking = False
    off = mlx_server._ReasoningBudget(plain, budget=1, message="Stop.")
    off.observe(True)
    assert not off.fired


def test_generate_puts_extra_processors_after_the_penalties(monkeypatch):
    seen = {}
    monkeypatch.setattr(mlx_server, "make_logits_processors", lambda **kw: ["penalty"])
    monkeypatch.setattr(mlx_server, "stream_generate", lambda *a, **k: (seen.update(k), iter([]))[1])
    list(mlx_server._generate(model=None, tokenizer=None, ids=[0], prompt_tokens=1,
                              req={"repetition_penalty": 1.1}, max_context=0,
                              extra_processors=["budget"]))
    assert seen["logits_processors"] == ["penalty", "budget"]


def _stream_once(monkeypatch, body: dict) -> list[dict]:
    """POST one streaming request to a real Handler on an ephemeral port; return the SSE chunks."""
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    monkeypatch.setattr(mlx_server, "_fit_prompt_to_context", lambda *a, **k: ([0], 7))

    def fake_generate(*_a, **_k):
        yield "hel", 7, 1, None
        yield "lo", 7, 2, "stop"

    monkeypatch.setattr(mlx_server, "_generate", fake_generate)
    monkeypatch.setattr(mlx_server, "_log_turn", lambda *a, **k: None)
    tok = _MarkerTokenizer()
    tok.has_thinking = False
    tok.has_tool_calling = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), mlx_server._make_handler(None, tok, "m", 0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
                                     data=json.dumps({"stream": True, "messages": [{"role": "user", "content": "hi"}], **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        raw = urllib.request.urlopen(req, timeout=10).read().decode()
    finally:
        server.shutdown()
    return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]


def test_stream_reports_usage_when_include_usage_is_requested(monkeypatch):
    chunks = _stream_once(monkeypatch, {"stream_options": {"include_usage": True}})
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9,
                                   "completion_tokens_details": {"reasoning_tokens": 0}}
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == "hello"


def test_stream_omits_usage_unless_asked(monkeypatch):
    assert all("usage" not in c for c in _stream_once(monkeypatch, {}))
