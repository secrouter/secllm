"""The llama.cpp backend: per-model backend selection, GGUF catalog fields, the llama-server
command, single-file downloads, and the launcher that resolves the GGUF and execs the server."""

from __future__ import annotations

import json
import logging
import time

import pytest

import secllm.downloads as dl
from secllm.backends import LLAMACPP_DEFAULT_CONTEXT, build_launch_command
from secllm.backends import llamacpp_launch
from secllm.catalog import Catalog, Model, validate
from secllm.config import Config

GGUF_REPO = "ggml-org/Inkling-2-Mini-GGUF"
GGUF_FILE = "Inkling-2-Mini-Q8_0.gguf"
REV = "e8a2cecf0e78914f07cc27b9be711a9b2c7561d9"


def _cfg(backend: str = "mlx", **overrides) -> Config:
    base = dict(
        host="0.0.0.0", port=11400, admin_token="t", admin_token_generated=False,
        api_token="", data_dir="/tmp/x", catalog_path="", backend=backend,
        worker_host="127.0.0.1", worker_port_base=12000, max_loaded=0, autostart=[],
        health_interval=10.0, health_timeout=5.0, startup_grace=600.0,
        gpu_memory_utilization=0.9, vllm_extra_args=[],
    )
    base.update(overrides)
    return Config(**base)


def _inkling(**overrides) -> Model:
    base = dict(
        id="inkling-2-mini", name="Inkling 2 Mini", description="d",
        hf_model="thinkingmachines/Inkling-2-Mini", origin="US (Thinking Machines)",
        vllm_args=["--max-model-len", "262144"], backend="llamacpp",
        gguf_model=GGUF_REPO, gguf_file=GGUF_FILE, revision=REV,
    )
    base.update(overrides)
    return Model(**base)


def _entry(**overrides) -> dict:
    base = {"id": "inkling-2-mini", "hf_model": "thinkingmachines/Inkling-2-Mini",
            "backend": "llamacpp", "gguf_model": GGUF_REPO, "gguf_file": GGUF_FILE}
    base.update(overrides)
    return base


def _flag(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


# ---- catalog ---------------------------------------------------------------------------------

def test_catalog_loads_llamacpp_fields(tmp_path):
    path = tmp_path / "models.json"
    path.write_text('{"models": [' + json.dumps(_entry(revision=REV)) + "]}")
    model = Catalog.load(str(path)).get("inkling-2-mini")
    assert (model.backend, model.gguf_model, model.gguf_file) == ("llamacpp", GGUF_REPO, GGUF_FILE)
    assert model.to_dict()["gguf_file"] == GGUF_FILE


def test_validate_accepts_a_llamacpp_entry():
    assert validate({"models": [_entry()]}) == []


def test_validate_rejects_an_unknown_backend():
    errors = validate({"models": [_entry(backend="ollama")]})
    assert any("backend must be one of" in e for e in errors)


def test_validate_requires_gguf_file_when_pinned_to_llamacpp():
    entry = _entry()
    del entry["gguf_file"]
    assert any("needs gguf_file" in e for e in validate({"models": [entry]}))


@pytest.mark.parametrize("bad", ["../../etc/passwd.gguf", "/abs/model.gguf", "model.bin", "a/../b.gguf"])
def test_validate_rejects_gguf_file_outside_the_repo_or_not_gguf(bad):
    errors = validate({"models": [_entry(gguf_file=bad)]})
    assert any("gguf_file must be a relative .gguf path" in e for e in errors)


def test_validate_accepts_a_gguf_file_in_a_subfolder():
    assert validate({"models": [_entry(gguf_file="Q8_0/Inkling-2-Mini-Q8_0.gguf")]}) == []


def test_validate_only_warns_for_missing_gguf_under_instance_wide_llamacpp(caplog):
    entry = {"id": "m", "hf_model": "org/m"}
    with caplog.at_level(logging.WARNING, logger="secllm.catalog"):
        assert validate({"models": [entry]}, backend="llamacpp") == []
    assert "no gguf_file" in caplog.text


def test_per_model_backend_overrides_the_instance_backend_for_mlx_warning(caplog):
    # An mlx instance serving a llamacpp entry must not warn about its missing mlx_model.
    with caplog.at_level(logging.WARNING, logger="secllm.catalog"):
        validate({"models": [_entry()]}, backend="mlx")
    assert "no mlx_model" not in caplog.text


def test_effective_backend_repo_and_patterns():
    model = _inkling()
    assert model.effective_backend("mlx") == "llamacpp"
    assert model.repo_id("llamacpp") == GGUF_REPO
    assert model.download_patterns("llamacpp") == [GGUF_FILE]
    plain = _inkling(backend="", gguf_model="", gguf_file="", mlx_model="mlx-community/x")
    assert plain.effective_backend("mlx") == "mlx"
    assert plain.repo_id("mlx") == "mlx-community/x"
    assert plain.download_patterns("mlx") is None


# ---- launch command ----------------------------------------------------------------------------

def test_llamacpp_model_on_an_mlx_instance_launches_llama_server():
    cmd = build_launch_command(_cfg("mlx"), _inkling(), port=12002)
    assert cmd[1:3] == ["-m", "secllm.backends.llamacpp_launch"]
    assert (_flag(cmd, "--repo"), _flag(cmd, "--file"), _flag(cmd, "--revision")) == (GGUF_REPO, GGUF_FILE, REV)
    server_args = cmd[cmd.index("--") + 1:]
    assert _flag(cmd, "--server") == "llama-server"
    assert (_flag(server_args, "--host"), _flag(server_args, "--port")) == ("127.0.0.1", "12002")
    assert _flag(server_args, "--alias") == "inkling-2-mini"
    assert _flag(server_args, "--ctx-size") == "262144"  # the catalog's curated --max-model-len
    assert _flag(server_args, "--parallel") == "1"
    assert _flag(server_args, "--reasoning-format") == "deepseek"
    assert _flag(server_args, "--n-predict") == "32768"
    for flag in ("--jinja", "--no-webui", "--no-slots"):
        assert flag in server_args


def test_mlx_model_on_the_same_instance_still_launches_mlx():
    laguna = _inkling(id="laguna", backend="", gguf_model="", gguf_file="",
                      mlx_model="mlx-community/Laguna-XS-2.1-4bit")
    cmd = build_launch_command(_cfg("mlx"), laguna, port=12000)
    assert cmd[1:3] == ["-m", "secllm.backends.mlx_server"]


def test_llamacpp_context_override_and_default():
    cmd = build_launch_command(_cfg(), _inkling(), port=12002, context_length=65536)
    assert _flag(cmd, "--ctx-size") == "65536"
    cmd = build_launch_command(_cfg(), _inkling(vllm_args=[]), port=12002)
    assert _flag(cmd, "--ctx-size") == str(LLAMACPP_DEFAULT_CONTEXT)


def test_llamacpp_omits_revision_when_unpinned():
    cmd = build_launch_command(_cfg(), _inkling(revision=None), port=12002)
    assert "--revision" not in cmd[:cmd.index("--")]


def test_llamacpp_server_path_and_extra_args_from_config():
    cfg = _cfg(llamacpp_server="/opt/llama.cpp/bin/llama-server", llamacpp_args=["--threads", "8"])
    cmd = build_launch_command(cfg, _inkling(), port=12002)
    assert _flag(cmd, "--server") == "/opt/llama.cpp/bin/llama-server"
    assert cmd[-2:] == ["--threads", "8"]


def test_llamacpp_sampling_override_maps_to_flags_and_skips_unknown(caplog):
    model = _inkling(sampling_override={"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                        "repetition_penalty": 1.1, "mirostat": 2})
    with caplog.at_level(logging.WARNING, logger="secllm.backends"):
        cmd = build_launch_command(_cfg(), model, port=12002)
    assert (_flag(cmd, "--temp"), _flag(cmd, "--top-p"), _flag(cmd, "--top-k")) == ("1.0", "0.95", "20")
    assert _flag(cmd, "--repeat-penalty") == "1.1"
    assert "mirostat" in caplog.text and "--mirostat" not in cmd


def test_instance_wide_llamacpp_backend():
    cmd = build_launch_command(_cfg("llamacpp"), _inkling(backend=""), port=12002)
    assert cmd[1:3] == ["-m", "secllm.backends.llamacpp_launch"]


def test_config_reads_llamacpp_env(monkeypatch):
    monkeypatch.setenv("SECLLM_BACKEND", "llamacpp")
    monkeypatch.setenv("SECLLM_LLAMACPP_SERVER", "/usr/local/bin/llama-server")
    monkeypatch.setenv("SECLLM_LLAMACPP_ARGS", "--threads 8  --mlock")
    cfg = Config.from_env()
    assert cfg.backend == "llamacpp"
    assert cfg.llamacpp_server == "/usr/local/bin/llama-server"
    assert cfg.llamacpp_args == ["--threads", "8", "--mlock"]


# ---- downloads ---------------------------------------------------------------------------------

def test_download_fetches_only_the_named_gguf(monkeypatch):
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return f"/cache/models--x/snapshots/{REV}"

    monkeypatch.setattr(dl, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(dl, "_repo_total_bytes", lambda *a, **k: 0)
    done = []
    d = dl.Downloads()
    d.start("inkling-2-mini", GGUF_REPO, revision=REV, patterns=[GGUF_FILE],
            on_done=lambda *a: done.append(a))
    for _ in range(100):
        if done:
            break
        time.sleep(0.01)
    assert calls == [(GGUF_REPO, {"revision": REV, "allow_patterns": [GGUF_FILE]})]
    assert done[0][1] is True and done[0][3] == REV


def test_repo_total_bytes_counts_only_matching_files(monkeypatch):
    class Sibling:
        def __init__(self, name, size):
            self.rfilename, self.size = name, size

    class Info:
        siblings = [Sibling(GGUF_FILE, 27_800), Sibling("Inkling-2-Mini-BF16.gguf", 52_200),
                    Sibling("README.md", 5)]

    class FakeApi:
        def model_info(self, *a, **k):
            return Info()

    monkeypatch.setattr(dl, "HfApi", FakeApi)
    assert dl._repo_total_bytes(GGUF_REPO, REV, [GGUF_FILE]) == 27_800
    assert dl._repo_total_bytes(GGUF_REPO, REV) == 27_800 + 52_200 + 5


def test_is_cached_checks_only_the_gguf(monkeypatch):
    seen = {}

    def fake_snapshot_download(repo_id, **kwargs):
        seen.update(kwargs)
        return "/fake"

    monkeypatch.setattr(dl, "snapshot_download", fake_snapshot_download)
    assert dl.is_cached(GGUF_REPO, REV, [GGUF_FILE]) is True
    assert seen["allow_patterns"] == [GGUF_FILE] and seen["local_files_only"] is True


# ---- launcher ------------------------------------------------------------------------------------

def test_launcher_resolves_the_pinned_file_then_execs_llama_server(monkeypatch):
    fetched, execs = [], []
    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda repo, file, revision=None: fetched.append((repo, file, revision))
                        or f"/cache/{file}")
    monkeypatch.setattr(llamacpp_launch.os, "execvp", lambda prog, argv: execs.append((prog, argv)))
    rc = llamacpp_launch.main(["--repo", GGUF_REPO, "--file", GGUF_FILE, "--revision", REV,
                               "--server", "/bin/llama-server", "--", "--port", "12002"])
    assert rc == 0
    assert fetched == [(GGUF_REPO, GGUF_FILE, REV)]
    assert execs == [("/bin/llama-server",
                      ["/bin/llama-server", "-m", f"/cache/{GGUF_FILE}", "--port", "12002"])]


def test_launcher_reports_a_missing_server(monkeypatch, capsys):
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "/cache/x.gguf")

    def missing(prog, argv):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(llamacpp_launch.os, "execvp", missing)
    rc = llamacpp_launch.main(["--repo", GGUF_REPO, "--file", GGUF_FILE, "--server", "nope", "--"])
    assert rc == 127
    assert "SECLLM_LLAMACPP_SERVER" in capsys.readouterr().err


def test_launcher_download_failure_is_not_swallowed(monkeypatch):
    def offline(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    with pytest.raises(OSError, match="offline"):
        llamacpp_launch.main(["--repo", GGUF_REPO, "--file", GGUF_FILE, "--"])


def test_per_model_llamacpp_args_come_before_the_instance_args():
    cfg = _cfg(llamacpp_args=["--threads", "8"])
    cmd = build_launch_command(cfg, _inkling(llamacpp_args=["--ubatch-size", "128"]), port=12002)
    assert cmd[-4:] == ["--ubatch-size", "128", "--threads", "8"]


def test_validate_llamacpp_args_must_be_strings():
    assert validate({"models": [_entry(llamacpp_args=["--ubatch-size", "128"])]}) == []
    errors = validate({"models": [_entry(llamacpp_args=["--ubatch-size", 128])]})
    assert any("llamacpp_args must be a list of strings" in e for e in errors)
