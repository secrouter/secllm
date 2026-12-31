"""Backends — how SecLLM launches a worker (a subprocess serving OpenAI on a port).

Every backend produces an OpenAI-compatible server on ``worker_host:port`` with a ``/health``
endpoint, so the supervisor, health monitor, and router treat them identically:

* ``vllm``  — ``vllm serve <hf_model> …`` (GPU/Linux; the real inference engine).
* ``mlx``   — a tiny stdlib server (:mod:`secllm.backends.mlx_server`) using Apple's ``mlx-lm``;
  the real inference engine on Apple Silicon (macOS-only optional dependency, see pyproject.toml).
* ``metal`` — vLLM's OWN OpenAI server (``vllm serve``) run from a separate Apple-Silicon venv
  with the vllm-metal plugin (``SECLLM_METAL_VENV``). Full vLLM engine on Metal — supports model
  architectures mlx-lm lacks (e.g. Gemma-4 unified). Loads the same MLX-format quants as ``mlx``.
* ``llamacpp`` — llama.cpp's ``llama-server`` on a GGUF file (:mod:`secllm.backends.llamacpp_launch`);
  for architectures the others don't support yet. A catalog entry can pick it with ``"backend"``.
* ``mock``  — a tiny stdlib server (:mod:`secllm.backends.mock_server`) for GPU-free dev/test.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from ..catalog import Model
from ..config import Config

HEALTH_PATH = "/health"

_log = logging.getLogger("secllm.backends")
# Backends we've already warned about (once per process, not once per model/load — a warning
# on every single load of every model would just be noise an operator tunes out).
_warned_no_revision_pin: set[str] = set()


def _warn_if_backend_cannot_pin(backend: str, model: Model) -> None:
    """The ``mock`` backend does no real download or inference at all — there's no actual
    weights fetch to pin, so a ``model.revision`` set on a mock-served model is silently a
    no-op otherwise. Warn once per backend per process so an operator relying on revision
    pinning for supply-chain review notices, rather than assuming it's honored everywhere."""
    if model.revision and backend not in _warned_no_revision_pin:
        _warned_no_revision_pin.add(backend)
        _log.warning(
            "backend=%s cannot pin a model revision (no real download/inference happens "
            "here) — revision %r on model %r is ignored", backend, model.revision, model.id,
        )


def worker_base_url(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def _vllm_args_with_context(model_args: list[str], context_length: int | None) -> list[str]:
    """``model_args`` (the catalog's own ``vllm_args``) with ``--max-model-len`` overridden to
    ``context_length`` when given — replacing an existing ``--max-model-len`` pair if the
    catalog entry already sets one, appending it otherwise. ``None`` (the default — no admin
    override for this load) returns ``model_args`` untouched."""
    if context_length is None:
        return list(model_args)
    args = list(model_args)
    if "--max-model-len" in args:
        args[args.index("--max-model-len") + 1] = str(context_length)
        return args
    return args + ["--max-model-len", str(context_length)]


def _catalog_max_model_len(model: Model) -> int | None:
    """The ``--max-model-len`` value inside the catalog's own ``vllm_args`` for ``model`` —
    ``None`` when the entry doesn't set one. The metal backend needs this because it composes
    its own command instead of passing ``vllm_args`` through like the vllm path does: the
    catalog value is the CURATED serving context (e.g. 32768 for Gemma), deliberately distinct
    from ``model.context_length`` (the architectural max — 262144 for Gemma — which as a
    KV-cache bound would OOM unified memory)."""
    args = model.vllm_args
    try:
        return int(args[args.index("--max-model-len") + 1])
    except (ValueError, IndexError):
        return None


def _tool_call_args(model: Model) -> list[str]:
    """vLLM flags to turn on server-side tool/function calling for ``model`` — BOTH
    ``--enable-auto-tool-choice`` and its model-specific ``--tool-call-parser`` (vLLM rejects a
    tool request with a 400 unless both are set). Empty when the catalog gives the model no
    ``tool_call_parser`` (tool calling stays off). Shared by the vllm and metal backends."""
    if not model.tool_call_parser:
        return []
    return ["--enable-auto-tool-choice", "--tool-call-parser", model.tool_call_parser]


def _sampling_args(model: Model) -> list[str]:
    """vLLM's ``--override-generation-config`` for ``model``, when the catalog gives it a
    ``sampling_override`` — this replaces the fields it names in the model's own
    ``generation_config.json`` defaults (applied only when a request omits the param). Used to
    tame a model that garbles at its shipped default: the Gemma 4 26B 4-bit quant gives stray
    non-Latin tokens inflated logits, so a greedy default (temperature 0.0) keeps output clean
    without forcing every client to send one. Empty when the model sets no override. Shared by
    the vllm and metal backends (mlx/mock do their own sampling)."""
    if not model.sampling_override:
        return []
    return ["--override-generation-config", json.dumps(model.sampling_override)]


# llama-server's context window when neither a per-load override nor the catalog's own
# --max-model-len sets one — bounded for the same reason as the metal default (the KV cache).
LLAMACPP_DEFAULT_CONTEXT = 8192
# llama-server's own default output cap is unlimited (-1), so a reasoning model stuck in a loop
# would generate until the context fills. Same server-side default as the mlx backend; a request's
# max_tokens / max_completion_tokens still sets its own.
LLAMACPP_DEFAULT_MAX_TOKENS = 32768
# sampling_override keys → llama-server flags (these set its defaults; a request's own sampling
# params still win, as with vLLM's --override-generation-config).
_LLAMACPP_SAMPLING_FLAGS = {
    "temperature": "--temp",
    "top_p": "--top-p",
    "top_k": "--top-k",
    "min_p": "--min-p",
    "repetition_penalty": "--repeat-penalty",
    "presence_penalty": "--presence-penalty",
    "frequency_penalty": "--frequency-penalty",
}


def _llamacpp_sampling_args(model: Model) -> list[str]:
    args: list[str] = []
    for key, value in model.sampling_override.items():
        flag = _LLAMACPP_SAMPLING_FLAGS.get(key)
        if flag is None:
            _log.warning("llamacpp: sampling_override key %r on model %r has no llama-server "
                         "flag and is ignored", key, model.id)
            continue
        args += [flag, str(value)]
    return args


def _llamacpp_command(
    cfg: Config, model: Model, port: int, context_length: int | None,
) -> list[str]:
    """llama.cpp's ``llama-server`` serving the catalog entry's GGUF file, started through
    :mod:`secllm.backends.llamacpp_launch` (which resolves the pinned file in the HF cache, then
    execs the server). Tool calling and the reasoning split come from llama.cpp's own chat-template
    parsers (``--jinja``; thoughts go to ``reasoning_content``, like the mlx backend), so
    ``tool_call_parser`` isn't used here.

    ``--parallel 1`` gives the one sequence the whole context window (llama-server's auto mode
    would split it across slots, so a 256k agent session couldn't use 256k); requests queue, as
    on the mlx backend. The built-in web UI and the slots endpoint (which shows prompt text) are
    turned off, since nothing should talk to a worker except SecLLM's router."""
    ctx_len = context_length or _catalog_max_model_len(model) or LLAMACPP_DEFAULT_CONTEXT
    cmd = [
        sys.executable, "-m", "secllm.backends.llamacpp_launch",
        "--repo", model.repo_id("llamacpp"), "--file", model.gguf_file,
    ]
    if model.revision:
        cmd += ["--revision", model.revision]
    cmd += [
        "--server", cfg.llamacpp_server, "--",
        "--host", cfg.worker_host, "--port", str(port), "--alias", model.id,
        "--ctx-size", str(ctx_len), "--parallel", "1", "--n-gpu-layers", "999",
        "--n-predict", str(LLAMACPP_DEFAULT_MAX_TOKENS),
        "--jinja", "--reasoning-format", "deepseek",
        "--no-webui", "--no-slots",
    ]
    return (cmd + _llamacpp_sampling_args(model) + list(model.llamacpp_args)
            + list(cfg.llamacpp_args))


def build_launch_command(
    cfg: Config, model: Model, port: int, context_length: int | None = None,
    memory_fraction: float | None = None,
) -> list[str]:
    """``context_length`` (tokens), when given, overrides the catalog's own context-length
    default for THIS load only — vLLM's ``--max-model-len`` or the mlx backend's own
    ``--max-context`` (see :mod:`secllm.backends.mlx_server`). ``None`` (the default) leaves
    each backend at its catalog-configured default: for vllm the ``vllm_args`` pass through
    untouched; for metal the catalog's own ``--max-model-len`` (when its ``vllm_args`` set
    one) is used, falling back to ``cfg.metal_max_model_len`` for models without one. The
    mock backend ignores it entirely — it does no real inference, so a context cap is
    meaningless there.

    ``memory_fraction`` (0..1), when given, is the per-GPU VRAM share the co-residency
    scheduler (see :mod:`secllm.gpu`) picked for this worker — passed to vLLM as
    ``--gpu-memory-utilization`` so two models on one card don't each grab the global default
    and OOM it. ``None`` (unmanaged host / no GPU inventory) keeps ``cfg.gpu_memory_utilization``,
    exactly as before. Only the vLLM path uses it; mlx and mock ignore it.

    ``model.revision``, when set, pins the exact HF commit/tag every real-inference backend
    loads (vLLM's own ``--revision``, honored by both the ``vllm`` and ``metal`` paths since
    both run ``vllm serve``; the ``mlx`` backend's own ``--revision`` — see
    :mod:`secllm.backends.mlx_server`). The ``mock`` backend can't pin anything (no real
    download happens) — see :func:`_warn_if_backend_cannot_pin`.

    The backend is the model's own (``Model.backend``) when its catalog entry sets one, else
    ``cfg.backend`` — so one instance can serve models through different backends."""
    backend = model.effective_backend(cfg.backend)
    if backend == "llamacpp":
        return _llamacpp_command(cfg, model, port, context_length)
    if backend == "mock":
        _warn_if_backend_cannot_pin(backend, model)
        return [
            sys.executable, "-m", "secllm.backends.mock_server",
            "--host", cfg.worker_host, "--port", str(port), "--model", model.id,
        ]
    if backend == "mlx":
        cmd = [
            sys.executable, "-m", "secllm.backends.mlx_server",
            "--host", cfg.worker_host, "--port", str(port), "--model", model.id,
            "--hf-model", model.repo_id("mlx"),
        ]
        if context_length is not None:
            cmd += ["--max-context", str(context_length)]
        if model.revision:
            cmd += ["--revision", model.revision]
        if model.sampling_override:
            cmd += ["--sampling-defaults", json.dumps(model.sampling_override)]
        if model.reasoning_budget is not None:
            cmd += ["--reasoning-budget", str(model.reasoning_budget)]
        return cmd
    if backend == "metal":
        # vLLM's own OpenAI server, run from the external vllm-metal venv (separate 3.12
        # interpreter — can't be imported here). Loads the same MLX quant as the mlx backend
        # (repo_id("metal")); --served-model-name exposes the friendly catalog id. --enforce-eager
        # skips torch.compile/CUDAGraph setup (no Triton on Metal — vLLM falls back anyway).
        vllm_bin = str(Path(cfg.metal_venv).expanduser() / "bin" / "vllm")
        cmd = [
            vllm_bin, "serve", model.repo_id("metal"),
            "--host", cfg.worker_host,
            "--port", str(port),
            "--served-model-name", model.id,
            # Same context-default rule as the vllm path: an explicit override wins, else the
            # catalog's curated --max-model-len (from the model's vllm_args), else the global
            # metal default. Without the catalog value, agent clients asking for e.g. 16k
            # completions against a model curated for 32768 got vLLM 400s at the flat 8192.
            "--max-model-len",
            str(context_length or _catalog_max_model_len(model) or cfg.metal_max_model_len),
            # Cap each worker's unified-memory reservation (vLLM pre-allocates its KV cache to this
            # fraction) so co-resident models don't each grab ~90% and OOM the machine. Per-model:
            # the catalog's own ``vram_fraction`` (right-sized for the model — a 3B needs far less
            # than a 26B), falling back to the global Config.metal_mem_util when a model leaves it
            # unset. ``memory_fraction`` (a scheduler-supplied override) wins if ever passed.
            "--gpu-memory-utilization",
            str(memory_fraction or model.vram_fraction or cfg.metal_mem_util),
            "--enforce-eager",
        ]
        if model.revision:
            cmd += ["--revision", model.revision]
        return cmd + _tool_call_args(model) + _sampling_args(model)
    # vLLM: expose the friendly catalog id as the served model name.
    cmd = [
        "vllm", "serve", model.hf_model,
        "--host", cfg.worker_host,
        "--port", str(port),
        "--served-model-name", model.id,
        "--gpu-memory-utilization", str(memory_fraction or cfg.gpu_memory_utilization),
    ]
    if model.revision:
        cmd += ["--revision", model.revision]
    return (cmd + _vllm_args_with_context(model.vllm_args, context_length)
            + _tool_call_args(model) + _sampling_args(model) + list(cfg.vllm_extra_args))
