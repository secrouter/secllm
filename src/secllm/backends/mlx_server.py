"""A real OpenAI-compatible inference server backed by Apple's MLX (Metal) — the macOS-native
counterpart to the ``vllm`` backend (see this package's ``__init__.py`` module docstring).

Loads ONE model via ``mlx_lm`` at process startup — blocking, so the process doesn't start
listening until the model is actually ready. The supervisor's health poll just sees "connection
refused" until then, then healthy the moment it can actually serve (matching the generous
``SECLLM_STARTUP_GRACE`` default, 600s, for a large model's first-time download). Model
switching is handled by the supervisor killing this process and spawning a new one for the new
model — the same as ``vllm serve``, not an in-process swap.

Serves ``/health``, ``/v1/models``, ``/v1/chat/completions`` (+ ``/v1/completions``), streaming
(SSE) and non-streaming, in the exact same response shape as :mod:`secllm.backends.mock_server`
(the reference implementation every backend mirrors) — but with real generated text and real
token counts instead of an echo.

MLX's GPU/Metal stream is THREAD-LOCAL — it's only set up on whatever thread called ``load()``
(here, the main thread). Generating on any other thread fails outright ("There is no
Stream(gpu, 1) in current thread", confirmed empirically), not just racily — so unlike
mock_server's plain ``ThreadingHTTPServer``, every GENERATION runs on the main thread MLX was
initialized on: HTTP is served from worker threads (``ThreadingHTTPServer``), and each POST hands its
whole handling to :class:`_MainThreadRunner`, which runs jobs one at a time on the main thread. That
keeps generation serialized (a shared model's KV cache needs it) while ``/health`` keeps answering
mid-generation — the supervisor probes it every few seconds and restarts a worker that stops
answering, which with a single-threaded server killed any reply longer than ~30s.

``--max-context`` (optional; unset = no cap, the pre-existing behavior) is enforced HERE, not
just documented — MLX itself has no ``--max-model-len``-equivalent flag, so a context cap only
means something if this server does the work: :func:`_fit_prompt_to_context` drops the OLDEST
non-system messages (keeping the system message and the most recent turns) until the templated
prompt's token count fits, and :func:`_generate` additionally clamps ``max_tokens`` so
``prompt_tokens + max_tokens`` never exceeds the cap.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler


def _load_pinned(hf_model: str, revision: str | None):
    """``mlx_lm.load`` a model, pinning ``revision`` (an HF commit hash or tag) when given and
    the installed ``mlx_lm`` supports it. ``revision=None`` (the default) is a plain
    ``load(hf_model)`` — unchanged from before this parameter existed: floats to the repo's
    default branch. Checked via ``inspect.signature`` rather than just trying and catching
    ``TypeError`` — ``load()`` can raise its OWN ``TypeError`` for unrelated reasons (a bad
    model repo, e.g.), which we must not misreport as "this mlx_lm can't pin revisions"."""
    if not revision:
        return load(hf_model)
    if "revision" in inspect.signature(load).parameters:
        return load(hf_model, revision=revision)
    print(
        f"WARNING: installed mlx_lm has no revision= support in load() — loading "
        f"{hf_model!r} UNPINNED (floating), ignoring requested revision {revision!r}",
        file=sys.stderr,
    )
    return load(hf_model)

# Used when a request names no output cap. Sized for reasoning models: a 1024 default cut Flint off
# mid-reasoning (finish=length, no reply, no tool call), which a coding agent sees as a silent turn.
DEFAULT_MAX_TOKENS = 32768

# Reasoning tokens a thinking model may spend per reply before the server closes the thinking
# block for it (see _ReasoningBudget). Without a cap Flint reasoned until max_tokens (65,536 tokens,
# all reasoning, no answer), and requests carry no control this server could honor instead.
DEFAULT_REASONING_BUDGET = 8192
DEFAULT_REASONING_BUDGET_MESSAGE = (
    "Reasoning budget reached. Answer now: call the next tool or give your result.")


def _fit_prompt_to_context(
    tokenizer, messages: list[dict], max_context: int, tools: list | None = None
) -> tuple[list[int], int]:
    """Render ``messages`` via the model's own chat template — ``apply_chat_template`` returns
    TOKEN IDS directly here (verified against the installed mlx_lm; ``stream_generate`` accepts
    ``List[int]`` natively, so no separate encode/decode round-trip is needed). If the result
    is longer than ``max_context`` tokens, drop the OLDEST non-system message and re-render,
    repeating until it fits (or only one message is left, which is returned regardless — best
    effort, nothing left to drop). ``max_context <= 0`` means "no cap" (unset ``--max-context``,
    the pre-existing behavior) — skips all of this.

    ``tools`` (the request's OpenAI tool definitions) is passed through to the template, which
    renders them into the model's own tool-use preamble; omitted when the request has none.

    Returns ``(ids, prompt_tokens)``.
    """
    extra = {"tools": tools} if tools else {}
    if max_context <= 0:
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **extra)
        return ids, len(ids)
    system = [m for m in messages if m.get("role") == "system"]
    turns = [m for m in messages if m.get("role") != "system"]
    while True:
        ids = tokenizer.apply_chat_template(system + turns, add_generation_prompt=True, **extra)
        if len(ids) <= max_context or len(turns) <= 1:
            return ids, len(ids)
        turns = turns[1:]  # drop the oldest remaining turn, keep the most recent context


def _prompt_from_request(req: dict) -> list[dict]:
    """OpenAI chat ``messages[]`` (preferred) or a plain ``prompt`` string (legacy
    /v1/completions callers), normalized to a ``messages[]`` list either way."""
    messages = copy.deepcopy(req.get("messages") or [])
    if not messages:
        messages = [{"role": "user", "content": str(req.get("prompt", ""))}]
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            m["content"] = "".join(p.get("text", "") for p in content if p.get("type") == "text")
        elif content is None:
            m["content"] = ""
        # OpenAI clients send tool-call arguments as a JSON string; chat templates iterate them
        # as a mapping (e.g. `fn.arguments.items()`), so decode before rendering.
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                except ValueError:
                    pass
    return messages


_SAMPLER_KEYS = ("temperature", "top_p", "top_k", "min_p")
_PENALTY_KEYS = ("repetition_penalty", "presence_penalty", "frequency_penalty")


class _OutputSplitter:
    """Incrementally splits generated text into ``reasoning_content``, ``content``, and raw
    tool-call bodies, using the tokenizer's own think/tool-call markers (mlx_lm infers these
    per model from its chat template). Holds back any tail that could be the start of a marker
    so a marker split across stream chunks is never leaked as content."""

    def __init__(self, tokenizer, ids: list[int], tools: list | None):
        thinking = bool(getattr(tokenizer, "has_thinking", False))
        self.think_start = tokenizer.think_start if thinking else None
        self.think_end = tokenizer.think_end if thinking else None
        tooling = bool(tools) and bool(getattr(tokenizer, "has_tool_calling", False))
        self.tc_start = tokenizer.tool_call_start if tooling else None
        self.tc_end = tokenizer.tool_call_end if tooling else None
        self.state = "content"
        if thinking:
            # The generation prompt may already have opened a think block.
            ts, te = tokenizer.rfind_think_start(ids), tokenizer.rfind_think_end(ids)
            if ts is not None and ts >= 0 and (te is None or ts > te):
                self.state = "reasoning"
        self.buf = ""
        self.tool_texts: list[str] = []
        self._tool_buf = ""

    def _markers(self) -> list[tuple[str, str]]:
        if self.state == "reasoning":
            return [(self.think_end, "content")] if self.think_end else []
        if self.state == "tool":
            return [(self.tc_end, "content")] if self.tc_end else []
        out = []
        if self.think_start:
            out.append((self.think_start, "reasoning"))
        if self.tc_start:
            out.append((self.tc_start, "tool"))
        return out

    def _emit(self, out: list[tuple[str, str]], text: str) -> None:
        if not text:
            return
        if self.state == "tool":
            self._tool_buf += text
            return
        kind = "reasoning_content" if self.state == "reasoning" else "content"
        if out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + text)
        else:
            out.append((kind, text))

    def feed(self, text: str, final: bool = False) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while True:
            markers = self._markers()
            hits = [(self.buf.find(mk), mk, nxt) for mk, nxt in markers]
            hits = [h for h in hits if h[0] >= 0]
            if hits:
                pos, mk, nxt = min(hits)
                self._emit(out, self.buf[:pos])
                if self.state == "tool":
                    self.tool_texts.append(self._tool_buf)
                    self._tool_buf = ""
                self.buf = self.buf[pos + len(mk):]
                self.state = nxt
                continue
            hold = 0 if final else max(
                (n for mk, _ in markers for n in range(len(mk) - 1, 0, -1)
                 if self.buf.endswith(mk[:n])), default=0)
            self._emit(out, self.buf[: len(self.buf) - hold])
            self.buf = self.buf[len(self.buf) - hold:]
            break
        if final and self._tool_buf:
            self.tool_texts.append(self._tool_buf)  # truncated call; the parser decides
            self._tool_buf = ""
        return out


class _ReasoningBudget:
    """Caps the tokens a reply spends inside its thinking block — llama.cpp's
    ``--reasoning-budget`` for this backend. The handler calls :meth:`observe` once per generated
    token with whether the reply is still reasoning (the :class:`_OutputSplitter`'s state); once
    ``budget`` reasoning tokens are spent, :meth:`processor` (a logits processor) forces
    ``"\\n\\n" + message`` and then the model's own end-of-thinking marker, one token per step, and
    the model goes on to its answer or tool call. The forced text is reasoning, so it lands in
    ``reasoning_content``.

    The processor runs a token ahead of the handler, so the cap can land a token or two late.
    Before forcing, it checks whether the model has just closed its thinking block on its own; if
    so, nothing is forced. ``reasoning_tokens`` counts every reasoning token, capped or not."""

    def __init__(self, tokenizer, budget: int, message: str = DEFAULT_REASONING_BUDGET_MESSAGE):
        end: tuple | list = ()
        if getattr(tokenizer, "has_thinking", False):
            # mlx_lm keeps the marker's token ids privately; encoding its text is the fallback.
            end = (getattr(tokenizer, "_think_end_tokens", None)
                   or tokenizer.encode(tokenizer.think_end, add_special_tokens=False))
        self.end_ids = [int(t) for t in end]
        self.budget = budget
        self.enabled = budget >= 0 and bool(self.end_ids)
        note = (tokenizer.encode("\n\n" + message, add_special_tokens=False)
                if message and self.enabled else [])
        self._forced = [int(t) for t in note] + self.end_ids
        self.reasoning_tokens = 0
        self.fired = False
        self._queue: list[int] = []
        self._checked = False

    def observe(self, reasoning: bool) -> None:
        if not reasoning:
            return
        self.reasoning_tokens += 1
        if self.enabled and not self.fired and self.reasoning_tokens >= self.budget:
            self.fired = True
            self._queue = list(self._forced)

    def processor(self, tokens, logits):
        if not self._queue:
            return logits  # the common path: no sync, no change
        if not self._checked:
            self._checked = True
            n = len(self.end_ids)
            if tokens.size >= n and [int(t) for t in tokens[-n:].tolist()] == self.end_ids:
                self._queue = []  # it closed its thinking itself in the token we couldn't see yet
                return logits
        forced = self._queue.pop(0)
        keep = mx.arange(logits.shape[-1]) == forced
        return mx.where(keep, mx.zeros_like(logits), mx.full(logits.shape, -mx.inf, dtype=logits.dtype))


def _parse_tool_calls(tokenizer, tool_texts: list[str], tools: list | None) -> list[dict]:
    """Parse raw tool-call bodies with the model's mlx_lm tool parser into OpenAI
    ``tool_calls``. A call the parser rejects (e.g. truncated mid-generation) is dropped and
    logged, matching mlx_lm's own server."""
    calls = []
    for text in tool_texts:
        try:
            parsed = tokenizer.tool_parser(text, tools)
        except Exception as e:  # noqa: BLE001 — parser errors vary by model format
            print(f"WARNING: dropped unparseable tool call ({type(e).__name__}: {e})",
                  file=sys.stderr)
            continue
        for tc in parsed if isinstance(parsed, list) else [parsed]:
            calls.append({
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": tc["name"],
                             "arguments": json.dumps(tc.get("arguments", {}), ensure_ascii=False)},
            })
    return calls


def _generate(model, tokenizer, ids: list[int], prompt_tokens: int, req: dict, max_context: int,
              defaults: dict | None = None, extra_processors: list | None = None):
    """Runs stream_generate to completion, yielding (text_piece, prompt_tokens,
    completion_tokens_so_far) — one shared code path for both the streaming and non-streaming
    HTTP handlers below. Safe to call directly (no lock): the server itself is single-threaded
    (see module docstring), so there's never a concurrent call to serialize against."""
    # OpenAI-compatible clients send either name (pi uses max_completion_tokens by default).
    max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or DEFAULT_MAX_TOKENS)
    if max_context > 0:
        # Clamp so prompt_tokens + max_tokens never exceeds the cap — a lone huge max_tokens
        # request against an already-near-the-cap prompt would otherwise still overrun it.
        max_tokens = max(1, min(max_tokens, max_context - prompt_tokens))
    kwargs = {"max_tokens": max_tokens}
    # Request values win; ``defaults`` (the catalog's sampling_override) fills what it omits.
    params = {k: v for k, v in (defaults or {}).items() if v is not None}
    params.update({k: req[k] for k in _SAMPLER_KEYS + _PENALTY_KEYS if req.get(k) is not None})
    if any(k in params for k in _SAMPLER_KEYS):
        # stream_generate has no direct temperature= kwarg — it takes a sampler callable
        # (generate_step's `sampler=`), built via mlx_lm.sample_utils.make_sampler(temp=...).
        kwargs["sampler"] = make_sampler(
            temp=float(params.get("temperature", 0.0)), top_p=float(params.get("top_p", 0.0)),
            top_k=int(params.get("top_k", 0)), min_p=float(params.get("min_p", 0.0)))
    penalties = {k: float(params[k]) for k in _PENALTY_KEYS if k in params}
    processors = list(make_logits_processors(**penalties)) if penalties else []
    # Last, so a forced token (the reasoning budget) isn't then penalized away.
    processors += list(extra_processors or [])
    if processors:
        kwargs["logits_processors"] = processors
    completion_tokens = 0
    for response in stream_generate(model, tokenizer, ids, **kwargs):
        # GenerationResponse already tracks both counts natively — no need to count ourselves.
        prompt_tokens = response.prompt_tokens or prompt_tokens
        completion_tokens = response.generation_tokens or completion_tokens
        yield response.text, prompt_tokens, completion_tokens, getattr(response, "finish_reason", None)


def _usage(prompt_tokens: int, completion_tokens: int, budget: _ReasoningBudget) -> dict:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": budget.reasoning_tokens}}


def _log_turn(model_id: str, stream: bool, prompt_tokens: int, completion_tokens: int, finish: str,
              chars: dict[str, int], calls: list[dict], splitter: "_OutputSplitter",
              budget: _ReasoningBudget) -> None:
    """One stderr line per request (the worker log) — counts and end state only, never content, so
    a turn that produced nothing visible (reasoning-only, a dropped tool call, a length cut) can be
    diagnosed without logging what the model said."""
    print(
        f"[secllm-mlx] model={model_id} stream={stream} prompt_tokens={prompt_tokens} "
        f"completion_tokens={completion_tokens} finish={finish} "
        f"reasoning_chars={chars.get('reasoning_content', 0)} content_chars={chars.get('content', 0)} "
        f"tool_calls={len(calls)} tool_texts={len(splitter.tool_texts)} ended_in={splitter.state} "
        f"reasoning_tokens={budget.reasoning_tokens} reasoning_capped={budget.fired}",
        file=sys.stderr, flush=True,
    )


class _MainThreadRunner:
    """Runs submitted jobs one at a time on the thread that calls :meth:`run_forever` (the main,
    MLX-initialized thread). :meth:`submit` blocks the calling HTTP thread until its job is done."""

    def __init__(self) -> None:
        self._jobs: "queue.Queue[tuple]" = queue.Queue()

    def submit(self, fn) -> None:
        done = threading.Event()
        self._jobs.put((fn, done))
        done.wait()

    def run_once(self, timeout: float | None = None) -> bool:
        try:
            fn, done = self._jobs.get(timeout=timeout)
        except queue.Empty:
            return False
        try:
            fn()
        except Exception as e:  # noqa: BLE001 — one failed request must never stop the loop
            print(f"WARNING: request handler failed: {type(e).__name__}: {e}", file=sys.stderr)
        finally:
            done.set()
        return True

    def run_forever(self) -> None:
        while True:
            self.run_once()


def _make_handler(model, tokenizer, model_id: str, max_context: int,
                  sampling_defaults: dict | None = None, run_on_main=None,
                  reasoning_budget: int = DEFAULT_REASONING_BUDGET,
                  reasoning_budget_message: str = DEFAULT_REASONING_BUDGET_MESSAGE):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):  # silence
            pass

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [
                    {"id": model_id, "object": "model", "owned_by": "secllm-mlx"}]})
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            # Generation must run on the MLX thread; GETs (/health) stay on this HTTP thread.
            if run_on_main is not None:
                run_on_main(self._handle_post)
            else:
                self._handle_post()

        def _handle_post(self):
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            try:
                req = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                req = {}
            tools = req.get("tools") or None
            if req.get("tool_choice") == "none":
                tools = None
            try:
                messages = _prompt_from_request(req)
                ids, prompt_tokens = _fit_prompt_to_context(tokenizer, messages, max_context, tools)
            except Exception as e:  # noqa: BLE001 — malformed chat history et al.
                self._json(400, {"error": {"message": f"invalid request: {e}"}})
                return
            created = int(time.time())
            splitter = _OutputSplitter(tokenizer, ids, tools)
            budget = _ReasoningBudget(tokenizer, reasoning_budget, reasoning_budget_message)
            procs = [budget.processor]

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def sse(delta, finish=None):
                    chunk = {
                        "id": "mlx", "object": "chat.completion.chunk", "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()

                sse({"role": "assistant"})
                finish = "stop"
                chars: dict[str, int] = {}
                completion_tokens = 0
                try:
                    for text, _pt, completion_tokens, reason in _generate(
                        model, tokenizer, ids, prompt_tokens, req, max_context, sampling_defaults,
                        procs,
                    ):
                        for kind, piece in splitter.feed(text):
                            chars[kind] = chars.get(kind, 0) + len(piece)
                            sse({kind: piece})
                        budget.observe(splitter.state == "reasoning")
                        finish = reason or finish
                    for kind, piece in splitter.feed("", final=True):
                        chars[kind] = chars.get(kind, 0) + len(piece)
                        sse({kind: piece})
                except Exception as e:  # noqa: BLE001 — surface as a normal SSE error chunk
                    sse({"content": f"\n[error: {e}]"})
                calls = _parse_tool_calls(tokenizer, splitter.tool_texts, tools)
                if calls:
                    sse({"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]})
                    finish = "tool_calls"
                _log_turn(model_id, True, prompt_tokens, completion_tokens, finish, chars, calls, splitter,
                          budget)
                sse({}, finish=finish)
                opts = req.get("stream_options")
                if isinstance(opts, dict) and opts.get("include_usage"):
                    # OpenAI's shape: a last chunk with empty choices carrying the turn's usage —
                    # SecRouter's per-user ledger and budgets read it (else streams count as 0).
                    usage = {"id": "mlx", "object": "chat.completion.chunk", "created": created,
                             "model": model_id, "choices": [],
                             "usage": _usage(prompt_tokens, completion_tokens, budget)}
                    self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            try:
                parts = {"content": [], "reasoning_content": []}
                completion_tokens = 0
                finish = "stop"
                for text, prompt_tokens, completion_tokens, reason in _generate(
                    model, tokenizer, ids, prompt_tokens, req, max_context, sampling_defaults, procs
                ):
                    for kind, piece in splitter.feed(text):
                        parts[kind].append(piece)
                    budget.observe(splitter.state == "reasoning")
                    finish = reason or finish
                for kind, piece in splitter.feed("", final=True):
                    parts[kind].append(piece)
            except Exception as e:  # noqa: BLE001
                self._json(500, {"error": {"message": str(e)}})
                return
            message = {"role": "assistant", "content": "".join(parts["content"]).strip()}
            reasoning = "".join(parts["reasoning_content"]).strip()
            if reasoning:
                message["reasoning_content"] = reasoning
            calls = _parse_tool_calls(tokenizer, splitter.tool_texts, tools)
            if calls:
                message["tool_calls"] = calls
                finish = "tool_calls"
            _log_turn(model_id, False, prompt_tokens, completion_tokens, finish,
                      {k: sum(len(p) for p in v) for k, v in parts.items()}, calls, splitter, budget)
            self._json(200, {
                "id": "mlx", "object": "chat.completion", "created": created, "model": model_id,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": _usage(prompt_tokens, completion_tokens, budget),
            })

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True, help="catalog id — echoed in responses")
    ap.add_argument("--hf-model", required=True, help="HF repo id mlx_lm loads")
    ap.add_argument("--max-context", type=int, default=0,
                     help="cap on prompt+completion tokens; 0 (default) = no cap. MLX has no "
                          "native flag for this — enforced in-process (see module docstring).")
    ap.add_argument("--revision", default=None,
                     help="HF commit hash or tag to pin; unset (default) floats to the repo's "
                          "default branch. Best-effort — falls back to unpinned with a stderr "
                          "warning if the installed mlx_lm has no revision= support.")
    ap.add_argument("--sampling-defaults", default="",
                     help="JSON object of default sampling params (temperature, top_p, top_k, "
                          "min_p, repetition_penalty, ...) applied when a request omits them — "
                          "the catalog's sampling_override.")
    ap.add_argument("--reasoning-budget", type=int, default=DEFAULT_REASONING_BUDGET,
                     help=f"most reasoning tokens per reply before the thinking block is closed "
                          f"for the model (default {DEFAULT_REASONING_BUDGET}; -1 = unlimited) — "
                          f"the catalog's reasoning_budget.")
    ap.add_argument("--reasoning-budget-message", default=DEFAULT_REASONING_BUDGET_MESSAGE,
                     help="note written before the end of thinking when the budget runs out.")
    args = ap.parse_args()
    sampling_defaults = json.loads(args.sampling_defaults) if args.sampling_defaults else {}
    # Blocking, on purpose — see module docstring: nothing listens until this returns, and every
    # generation then runs on this same thread (MLX's stream is thread-local).
    model, tokenizer = _load_pinned(args.hf_model, args.revision)
    runner = _MainThreadRunner()
    server = ThreadingHTTPServer(
        (args.host, args.port),
        _make_handler(model, tokenizer, args.model, args.max_context, sampling_defaults,
                      run_on_main=runner.submit, reasoning_budget=args.reasoning_budget,
                      reasoning_budget_message=args.reasoning_budget_message),
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
    runner.run_forever()


if __name__ == "__main__":
    main()
