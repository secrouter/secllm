"""Unit tests for build_launch_command's context-length override wiring across backends —
pure command construction, no subprocess involved (that's covered by test_secllm_e2e.py's
real-mock-subprocess flow)."""

from __future__ import annotations

from dataclasses import replace

from secllm.backends import _vllm_args_with_context, build_launch_command
from secllm.catalog import Model
from secllm.config import Config


def _cfg(backend: str) -> Config:
    return Config(
        host="0.0.0.0", port=11400, admin_token="t", admin_token_generated=False,
        api_token="", data_dir="/tmp/x", catalog_path="", backend=backend,
        worker_host="127.0.0.1", worker_port_base=12000, max_loaded=1, autostart=[],
        health_interval=10.0, health_timeout=5.0, startup_grace=600.0,
        gpu_memory_utilization=0.9, vllm_extra_args=[],
    )


def _model(**overrides) -> Model:
    base = dict(
        id="gpt-oss-20b", name="gpt-oss-20b", description="d", hf_model="openai/gpt-oss-20b",
        origin="US (OpenAI)", vllm_args=["--max-model-len", "32768"],
        mlx_model="mlx-community/gpt-oss-20b-MXFP4-Q8",
    )
    base.update(overrides)
    return Model(**base)


def test_vllm_args_with_context_replaces_existing_max_model_len():
    args = _vllm_args_with_context(["--max-model-len", "32768", "--other", "x"], 8192)
    assert args == ["--max-model-len", "8192", "--other", "x"]


def test_vllm_args_with_context_appends_when_absent():
    args = _vllm_args_with_context(["--other", "x"], 8192)
    assert args == ["--other", "x", "--max-model-len", "8192"]


def test_vllm_args_with_context_none_leaves_untouched():
    original = ["--max-model-len", "32768"]
    assert _vllm_args_with_context(original, None) == original


def test_build_launch_command_vllm_no_override_uses_catalog_default():
    cmd = build_launch_command(_cfg("vllm"), _model(), port=12000)
    assert cmd[:2] == ["vllm", "serve"]
    assert "--max-model-len" in cmd and cmd[cmd.index("--max-model-len") + 1] == "32768"


def test_build_launch_command_vllm_override_replaces_catalog_default():
    cmd = build_launch_command(_cfg("vllm"), _model(), port=12000, context_length=4096)
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"
    assert cmd.count("--max-model-len") == 1  # replaced, not duplicated


def test_build_launch_command_mlx_no_override_omits_max_context():
    cmd = build_launch_command(_cfg("mlx"), _model(), port=12000)
    assert "--max-context" not in cmd


def test_build_launch_command_mlx_override_adds_max_context():
    cmd = build_launch_command(_cfg("mlx"), _model(), port=12000, context_length=16384)
    assert cmd[cmd.index("--max-context") + 1] == "16384"


def test_build_launch_command_mock_ignores_context_length():
    cmd = build_launch_command(_cfg("mock"), _model(), port=12000, context_length=16384)
    assert "--max-context" not in cmd and "--max-model-len" not in cmd


def test_build_launch_command_vllm_uses_cfg_utilization_by_default():
    cmd = build_launch_command(_cfg("vllm"), _model(), port=12000)
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.9"


def test_build_launch_command_vllm_memory_fraction_overrides_utilization():
    # The scheduler-chosen per-GPU fraction replaces the global default for a co-resident worker.
    cmd = build_launch_command(_cfg("vllm"), _model(), port=12000, memory_fraction=0.45)
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.45"


def test_build_launch_command_mlx_ignores_memory_fraction():
    cmd = build_launch_command(_cfg("mlx"), _model(), port=12000, memory_fraction=0.45)
    assert "--gpu-memory-utilization" not in cmd and "0.45" not in cmd


def test_build_launch_command_metal_serves_mlx_repo_from_external_venv():
    # metal runs `vllm serve` from the external vllm-metal venv, loading the MLX quant
    # (repo_id("metal")) and exposing the friendly catalog id as the served model name.
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(cfg, _model(), port=12000)
    assert cmd[:2] == ["/opt/vm/bin/vllm", "serve"]
    assert cmd[2] == "mlx-community/gpt-oss-20b-MXFP4-Q8"  # the MLX quant, not hf_model
    assert cmd[cmd.index("--served-model-name") + 1] == "gpt-oss-20b"
    # _model() curates --max-model-len 32768 in vllm_args — the metal default honors it.
    assert cmd[cmd.index("--max-model-len") + 1] == "32768"
    assert "--enforce-eager" in cmd
    # Per-worker unified-memory cap so co-resident models don't each grab ~90% and OOM.
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.4"  # cfg.metal_mem_util default


def test_build_launch_command_metal_context_override_replaces_max_model_len():
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(cfg, _model(), port=12000, context_length=4096)
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"
    assert cmd.count("--max-model-len") == 1  # overridden, not duplicated


def test_build_launch_command_metal_default_prefers_catalog_vllm_args():
    # The catalog's curated serving context (its vllm_args --max-model-len), NOT the flat
    # global default — a Gemma curated for 32768 must not silently serve at 8192 (agent
    # clients asking for 16k completions were getting vLLM 400s), and NOT model.context_length
    # (262144 — the architectural max, which would OOM unified memory as a KV bound).
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(
        cfg, _model(vllm_args=["--max-model-len", "32768"], context_length=262144), port=12000)
    assert cmd[cmd.index("--max-model-len") + 1] == "32768"


def test_build_launch_command_metal_default_falls_back_to_cfg():
    # A model whose vllm_args curate no --max-model-len keeps the pre-existing behavior:
    # the global cfg.metal_max_model_len.
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(
        cfg, _model(vllm_args=["--tensor-parallel-size", "2"]), port=12000)
    assert cmd[cmd.index("--max-model-len") + 1] == "8192"  # cfg.metal_max_model_len default


def test_build_launch_command_metal_explicit_context_beats_catalog_value():
    # An admin's explicit per-load override outranks the catalog's curated default too.
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(
        cfg, _model(vllm_args=["--max-model-len", "32768"]), port=12000, context_length=16384)
    assert cmd[cmd.index("--max-model-len") + 1] == "16384"
    assert cmd.count("--max-model-len") == 1


def test_build_launch_command_metal_uses_per_model_vram_fraction():
    # A model's own vram_fraction sizes its --gpu-memory-utilization; the global metal_mem_util
    # is only the fallback for a model that leaves it unset (0.0).
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm", metal_mem_util=0.4)
    cmd = build_launch_command(cfg, _model(vram_fraction=0.35), port=12000)
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.35"
    # unset (0.0) → fallback to the global default
    cmd2 = build_launch_command(cfg, _model(vram_fraction=0.0), port=12000)
    assert cmd2[cmd2.index("--gpu-memory-utilization") + 1] == "0.4"


def test_build_launch_command_metal_tool_call_parser_enables_tools():
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(cfg, _model(tool_call_parser="gemma4"), port=12000)
    assert "--enable-auto-tool-choice" in cmd  # both flags required or vLLM 400s tool requests
    assert cmd[cmd.index("--tool-call-parser") + 1] == "gemma4"
    # no parser → tool calling stays off (no flags)
    off = build_launch_command(cfg, _model(tool_call_parser=""), port=12000)
    assert "--enable-auto-tool-choice" not in off and "--tool-call-parser" not in off


def test_build_launch_command_vllm_tool_call_parser_enables_tools():
    cmd = build_launch_command(_cfg("vllm"), _model(tool_call_parser="llama3_json"), port=12000)
    assert "--enable-auto-tool-choice" in cmd
    assert cmd[cmd.index("--tool-call-parser") + 1] == "llama3_json"


def test_build_launch_command_metal_sampling_override_passed():
    # A model's sampling_override becomes vLLM's --override-generation-config (JSON), taming a
    # model that garbles at its shipped default sampling (e.g. Gemma 4 26B 4-bit at temperature 1.0).
    import json as _json
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(
        cfg, _model(sampling_override={"temperature": 0.3, "top_p": 0.9}), port=12000)
    got = _json.loads(cmd[cmd.index("--override-generation-config") + 1])
    assert got == {"temperature": 0.3, "top_p": 0.9}
    # no override → flag absent
    off = build_launch_command(cfg, _model(sampling_override={}), port=12000)
    assert "--override-generation-config" not in off


def test_build_launch_command_vllm_sampling_override_passed():
    import json as _json
    cmd = build_launch_command(
        _cfg("vllm"), _model(sampling_override={"temperature": 0.3}), port=12000)
    got = _json.loads(cmd[cmd.index("--override-generation-config") + 1])
    assert got == {"temperature": 0.3}


# ---- revision pinning ---------------------------------------------------------------------


def test_build_launch_command_vllm_passes_revision_when_pinned():
    cmd = build_launch_command(_cfg("vllm"), _model(revision="deadbeef"), port=12000)
    assert cmd[cmd.index("--revision") + 1] == "deadbeef"


def test_build_launch_command_vllm_omits_revision_when_unpinned():
    cmd = build_launch_command(_cfg("vllm"), _model(revision=None), port=12000)
    assert "--revision" not in cmd


def test_build_launch_command_metal_passes_revision_when_pinned():
    cfg = replace(_cfg("metal"), metal_venv="/opt/vm")
    cmd = build_launch_command(cfg, _model(revision="v1.2.3"), port=12000)
    assert cmd[cmd.index("--revision") + 1] == "v1.2.3"


def test_build_launch_command_mlx_passes_revision_when_pinned():
    cmd = build_launch_command(_cfg("mlx"), _model(revision="abc"), port=12000)
    assert cmd[cmd.index("--revision") + 1] == "abc"


def test_build_launch_command_mlx_passes_a_catalog_reasoning_budget_only_when_set():
    cmd = build_launch_command(_cfg("mlx"), _model(reasoning_budget=4096), port=12000)
    assert cmd[cmd.index("--reasoning-budget") + 1] == "4096"
    # Unset: the mlx server's own default applies.
    assert "--reasoning-budget" not in build_launch_command(_cfg("mlx"), _model(), port=12000)


def test_build_launch_command_mlx_omits_revision_when_unpinned():
    cmd = build_launch_command(_cfg("mlx"), _model(revision=None), port=12000)
    assert "--revision" not in cmd


def test_build_launch_command_mock_cannot_pin_and_warns_once(monkeypatch, caplog):
    from secllm import backends as backends_mod
    monkeypatch.setattr(backends_mod, "_warned_no_revision_pin", set())
    with caplog.at_level("WARNING", logger="secllm.backends"):
        cmd = build_launch_command(_cfg("mock"), _model(revision="pinned"), port=12000)
    assert "--revision" not in cmd  # mock does no real download — nothing to pin
    assert any("cannot pin" in r.message for r in caplog.records)

    # Second call for the SAME backend must not warn again (once per process, not per load).
    caplog.clear()
    with caplog.at_level("WARNING", logger="secllm.backends"):
        build_launch_command(_cfg("mock"), _model(revision="pinned"), port=12001)
    assert not any("cannot pin" in r.message for r in caplog.records)


def test_build_launch_command_mock_no_warning_when_unpinned(monkeypatch, caplog):
    from secllm import backends as backends_mod
    monkeypatch.setattr(backends_mod, "_warned_no_revision_pin", set())
    with caplog.at_level("WARNING", logger="secllm.backends"):
        build_launch_command(_cfg("mock"), _model(revision=None), port=12000)
    assert not any("cannot pin" in r.message for r in caplog.records)
