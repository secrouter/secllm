# Configuration

SecLLM is configured entirely by **environment variables** (see `src/secllm/config.py`,
`auth.py`, and `audit.py` for the source of truth). There is no config file for the control
plane itself — only the model **catalog** (`models.json`, see the README) is a file.

## Core

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_HOST` | `0.0.0.0` | control-plane bind address |
| `SECLLM_PORT` | `11400` | control-plane bind port |
| `SECLLM_DATA_DIR` | `./data` | state directory (audit log, etc.) — give each co-located instance its own |
| `SECLLM_ADMIN_TOKEN` | auto-generated | bearer token for the console/control API; printed to the log on boot if unset (also the SSO break-glass credential) |
| `SECLLM_API_TOKEN` | — (open) | bearer token required on `/v1/*` inference routes; unset = open (defense in depth for CUI, e.g. behind SecRouter) |
| `SECLLM_CATALOG` | built-in | path to a `models.json`; unset uses the built-in US-origin catalog |

## Backend & workers

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_BACKEND` | `vllm` | `vllm` (GPU/CUDA) · `mock` (dev/CI, no GPU) · `mlx` (Apple Silicon, native) · `metal` (Apple Silicon, vLLM-Metal) · `llamacpp` (llama.cpp's `llama-server`, GGUF weights). A catalog entry's own `backend` overrides it for that model |
| `SECLLM_WORKER_HOST` | `127.0.0.1` | host each spawned model worker binds to |
| `SECLLM_WORKER_PORT_BASE` | `12000` | first port handed to spawned workers (increments per worker); give each co-located instance its own base |
| `SECLLM_VLLM_ARGS` | — | extra space-separated CLI args appended verbatim to every `vllm serve` invocation |
| `SECLLM_AUTOSTART` | — | comma-separated catalog model ids to load automatically at boot |

## Multi-model GPU scheduling

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_MAX_LOADED` | `0` | fixed cap on concurrently loaded models; `0` = no fixed cap — models coexist, bounded by real GPU capacity; `>0` restores evict-oldest **switch** semantics (e.g. `1` = one model at a time) |
| `SECLLM_GPU_MEMORY_UTILIZATION` | `0.90` | per-worker VRAM fraction (vLLM `--gpu-memory-utilization`) when a catalog entry sets no `vram_fraction` |
| `SECLLM_GPU_CAP` | `0.95` | max summed VRAM fraction the scheduler will pack onto one GPU, guarding against co-resident models OOMing a card |
| `SECLLM_GPUS` | — (auto) | usable GPU indices, e.g. `0,1,2`; empty auto-detects every GPU `nvidia-smi` reports |

## vLLM-Metal backend (Apple Silicon, `SECLLM_BACKEND=metal`)

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_METAL_VENV` | `~/.venv-vllm-metal` | path to the external arm64 Python 3.12 venv with vLLM + the vllm-metal plugin installed (run from its own `bin/vllm`, since it can't share SecLLM's interpreter) |
| `SECLLM_METAL_MAX_MODEL_LEN` | `8192` | default `--max-model-len` for metal workers, bounding KV-cache size |
| `SECLLM_METAL_MEM_UTIL` | `0.4` | fallback fraction of unified memory a metal worker reserves when its catalog entry sets no `vram_fraction` |

## llama.cpp backend (`SECLLM_BACKEND=llamacpp`, or a catalog entry's `"backend": "llamacpp"`)

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_LLAMACPP_SERVER` | `llama-server` | the `llama-server` binary to run; a bare name is looked up on `PATH` |
| `SECLLM_LLAMACPP_ARGS` | — | extra space-separated args appended to every `llama-server` invocation |

Use it for a model whose architecture the other backends don't support yet. The entry names its
weights with `gguf_model` (the Hugging Face repo) and `gguf_file` (the one `.gguf` in it to
serve), pinned by `revision` like any other entry. Downloads, the cache check and the progress
total cover only that file, never the other quantizations in the repo. Each worker runs:

```
llama-server -m <cached gguf_file> --alias <id> --ctx-size <context> --parallel 1
  --n-gpu-layers 999 --n-predict 32768 --jinja --reasoning-format deepseek --no-webui --no-slots
```

- **Context:** a per-load override, else the entry's `vllm_args` `--max-model-len`, else 8192.
  `--parallel 1` gives one sequence the whole window. Concurrent requests queue, as on `mlx`.
- **Tool calls and reasoning:** these come from llama.cpp's chat-template parsers (`--jinja`),
  so `tool_call_parser` isn't used. Thoughts are returned in `reasoning_content`, as on `mlx`.
- **Output cap:** `--n-predict 32768` is the default output cap (llama-server's own is
  unlimited). A request's `max_tokens` or `max_completion_tokens` sets its own.
- **Sampling:** `sampling_override` maps to `--temp`, `--top-p`, `--top-k`, `--min-p`,
  `--repeat-penalty`, `--presence-penalty` and `--frequency-penalty`. Other keys are logged and
  ignored.
- **Locked down:** the built-in web UI and the slots endpoint (which shows prompt text) are off.
  llama-server's built-in tools and agent proxy stay at their default, off.
- **Per-model args:** an entry's `llamacpp_args` (a list of strings) is added after these, and
  `SECLLM_LLAMACPP_ARGS` after that.

**Size the compute buffer, not just the KV cache.** Besides weights and KV cache, llama-server
reserves a compute buffer that for some architectures grows with context × `--ubatch-size`. For
Inkling 2 Mini at 262k context it is about 26 GB at the default ubatch of 512 and about 6.5 GB at
128, which costs about 12% in prompt speed. Set it per model, e.g.
`"llamacpp_args": ["--ubatch-size", "128"]`.

When the total exceeds Metal's working-set limit, llama-server logs `Insufficient Memory` during
warmup but still reports healthy, and requests then fail. After loading a new model, check its
worker log (`<data_dir>/logs/<id>.log`) for that line.

## Reasoning budget

A thinking model can reason until it reaches its output cap and never answer. SecLLM ignores
per-request controls such as `reasoning_effort`, so the cap is set per model:

- **mlx:** after 8192 reasoning tokens in a reply, the server writes "Reasoning budget reached.
  Answer now: call the next tool or give your result." and closes the model's thinking block. The
  model then gives its answer or tool call. The note is part of `reasoning_content`. An entry's
  `reasoning_budget` changes the limit (`-1` = unlimited). Usage reports the reasoning tokens in
  `completion_tokens_details.reasoning_tokens`, and each worker-log line shows
  `reasoning_tokens` and `reasoning_capped`.
- **llamacpp:** llama-server's own flags do the same. Unset, reasoning is unlimited, e.g.
  `"llamacpp_args": ["--ubatch-size", "128", "--reasoning-budget", "8192",
  "--reasoning-budget-message", "Reasoning budget reached. Answer now: …"]`.

The worker resolves the file in the Hugging Face cache, downloading it first when it isn't
there. Fetch a large file ahead of time with the console's **Download** button, because a worker
has `SECLLM_STARTUP_GRACE` to become healthy.

A model architecture is only as new as the `llama-server` build. Build llama.cpp from a pinned
release tag (`cmake -B build && cmake --build build --target llama-server`) and point
`SECLLM_LLAMACPP_SERVER` at it.

## Health & reload

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_HEALTH_INTERVAL` | `10` (s) | health-probe cadence |
| `SECLLM_HEALTH_TIMEOUT` | `5` (s) | per-probe timeout before a failure counts |
| `SECLLM_STARTUP_GRACE` | `600` (s) | time to let a newly-loading model become healthy before it's treated as failed |

## Admin-plane SSO (optional, off by default)

Off by default — the console and control API stay gated by `SECLLM_ADMIN_TOKEN` alone. Set
`SECLLM_OIDC_ISSUER` + `SECLLM_OIDC_AUDIENCE` to accept a SecSSO bearer JWT; add the client
secret + public URL + session secret for the full browser login. See
[security.md](security.md) for the auth model.

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_OIDC_ISSUER` | — (off) | SecSSO issuer URL; setting this + `_AUDIENCE` turns on admin-plane SSO (bearer) |
| `SECLLM_OIDC_AUDIENCE` | client id | expected token audience; only set explicitly if it differs from `SECLLM_OIDC_CLIENT_ID` |
| `SECLLM_OIDC_CLIENT_ID` | — | confidential client id for the browser (BFF) console login |
| `SECLLM_OIDC_CLIENT_SECRET` | — | confidential client secret for the browser login |
| `SECLLM_PUBLIC_URL` | — | this service's own external URL, used to build the OIDC `redirect_uri` |
| `SECLLM_SESSION_SECRET` | — | HS256 signing secret for the session + OIDC-flow cookies |
| `SECLLM_SESSION_TTL` | `43200` (12h, seconds) | browser session cookie lifetime |
| `SECLLM_ADMIN_GROUP` | `secllm-admins` | SecSSO group a login must carry to administer SecLLM; blank = any authenticated user is an admin |
| `SECLLM_OIDC_JWKS_URL` | — (discovered) | pin the JWKS endpoint instead of OIDC discovery (air-gapped setups without `/.well-known`) |
| `SECLLM_OIDC_AUTHORIZE_URL` | — (discovered) | pin the authorization endpoint instead of OIDC discovery |
| `SECLLM_OIDC_TOKEN_URL` | — (discovered) | pin the token endpoint instead of OIDC discovery |

The static `SECLLM_ADMIN_TOKEN` is always still accepted as a bootstrap / break-glass
credential, regardless of SSO configuration.

## Audit (admin-plane)

| Variable | Default | Meaning |
|---|---|---|
| `SECLLM_AUDIT_ENABLED` | `true` | admin-plane audit log (model load/unload/reload/download, rejected admin attempts); `false`/`0` disables it (every call becomes a no-op) |
| `SECLLM_AUDIT_PATH` | `<data_dir>/audit.jsonl` | hash-chained JSONL audit log path; override to point at an operator-provided protected / SIEM-forwarded volume — see [control-validation.md](control-validation.md) |

## The model catalog

`SECLLM_CATALOG` points at a `models.json` (see `models.example.json`); each entry can set
its own `vram_fraction`, `context_length`, `mlx_model` (MLX-format repo id), `vllm_args`,
tool-call parser, `revision`, `backend` (overriding `SECLLM_BACKEND` for that model), and
`gguf_model`/`gguf_file` for the llamacpp backend — see the README's catalog table and `src/secllm/catalog.py`
for the full schema (`validate()` is the single source of truth for what's required/allowed;
unknown keys are rejected fail-loud).

**Revision pinning.** `revision` (a Hugging Face commit hash or tag) pins the exact weights
fetched and served for that model — the model-weights analogue of the suite's `suite.toml`
dependency pinning: a fixed, supply-chain-reviewed set of weights instead of "whatever the
repo's default branch currently points at". Omitted (the default) floats, exactly as before
this field existed. Threaded through the download (`snapshot_download(..., revision=...)`,
with the *resolved* commit hash recorded in the `model.download` audit event even for a
floating tag), the local cache check, and the backend launch command (`vllm serve --revision`
for the `vllm`/`metal` backends; the `mlx` backend's own `--revision` CLI flag; the GGUF file
the `llamacpp` backend resolves). The `mock`
backend can't pin anything (no real download happens) and logs a warning if asked to.

**Hot-reload and CRUD.** `POST /admin/api/catalog/reload` re-reads `SECLLM_CATALOG` (or the
built-in catalog) from disk and atomically swaps it in — models already loaded keep running at
their launch-time settings; only a *future* load/reload sees the new entries, and a model whose
entry disappeared stays up but is flagged `orphaned: true` in `GET /admin/api/models`.
`GET /admin/api/catalog`, `PUT /admin/api/catalog/models/{id}` (upsert), and
`DELETE /admin/api/catalog/models/{id}` manage the file itself — admin-gated, schema-validated,
write-through (atomic, formatting-preserving) to `SECLLM_CATALOG`, and audited
(`catalog.reload` / `catalog.changed`, the latter with a field-name-only diff — never full
entry values). All of this 409s when the running catalog is the **built-in** one — SecLLM never
silently materializes a `models.json` on an operator's behalf; set `SECLLM_CATALOG` first.
