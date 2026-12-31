"""Starts llama.cpp's ``llama-server`` on one GGUF file from the Hugging Face cache.

Usage (built by :func:`secllm.backends.build_launch_command`, not meant to be run by hand)::

    python -m secllm.backends.llamacpp_launch --repo ORG/NAME --file F.gguf [--revision REV] \\
        --server llama-server -- <llama-server args>

It resolves ``--file`` with ``hf_hub_download`` — fetching it first when it isn't cached, pinned to
``--revision`` like every other SecLLM download — then *replaces this process* with
``llama-server -m <path> <args>``. The supervisor's process handle is therefore llama-server
itself: terminating the worker stops the server, and its output goes to the worker log.

The download runs here rather than in the supervisor so loading a model never blocks the control
plane; a large first download should still be done ahead of time with the console's Download
button, since the worker has ``SECLLM_STARTUP_GRACE`` to become healthy.
"""

from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        split = argv.index("--")
        own, server_args = argv[:split], argv[split + 1:]
    else:
        own, server_args = argv, []
    parser = argparse.ArgumentParser(prog="secllm.backends.llamacpp_launch")
    parser.add_argument("--repo", required=True, help="Hugging Face repo id holding the GGUF")
    parser.add_argument("--file", required=True, help="the .gguf file inside the repo")
    parser.add_argument("--revision", default=None, help="commit hash or tag to pin")
    parser.add_argument("--server", default="llama-server", help="llama-server binary")
    args = parser.parse_args(own)

    from huggingface_hub import hf_hub_download  # deferred: keeps --help and arg errors fast

    print(f"secllm-llamacpp: resolving {args.repo}/{args.file}"
          f"{f' @ {args.revision}' if args.revision else ''}", flush=True)
    path = hf_hub_download(args.repo, args.file, revision=args.revision)
    command = [args.server, "-m", path, *server_args]
    print(f"secllm-llamacpp: starting {' '.join(command)}", flush=True)
    try:
        os.execvp(args.server, command)
    except OSError as e:  # e.g. llama-server not installed / not on PATH
        print(f"secllm-llamacpp: cannot run {args.server!r}: {e} — install llama.cpp or set "
              "SECLLM_LLAMACPP_SERVER to the llama-server path", file=sys.stderr, flush=True)
        return 127
    return 0  # unreachable: execvp only returns by raising


if __name__ == "__main__":
    raise SystemExit(main())
