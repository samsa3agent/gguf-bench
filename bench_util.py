"""Shared helpers for the gguf-bench harness (no benchmark logic here)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request


def log(msg: str) -> None:
    print(f"[bench-gguf] {msg}", flush=True)


def _api_key(args) -> str:
    """API key for the endpoint: explicit flag > BENCH_API_KEY env > dummy.

    Strata CLI launches use --no-api-key (no auth); the Docker path and
    --base-url servers may require one.
    """
    return (getattr(args, "api_key", None)
            or os.environ.get("BENCH_API_KEY")
            or "local")


def run_cmd(cmd, cwd=None, env=None, timeout=None, capture=False):
    """Run a command; stream output unless capture=True. Returns CompletedProcess."""
    log("$ " + " ".join(str(c) for c in cmd[:6]) + (" ..." if len(cmd) > 6 else ""))
    return subprocess.run(
        [str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env,
        timeout=timeout, check=False,
        text=True, capture_output=capture,
    )


def http_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "bench-gguf/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ensure_pkg(import_name: str, pip_name: str | None = None) -> bool:
    try:
        __import__(import_name)
        return True
    except ImportError:
        pass
    log(f"installing missing dependency: {pip_name or import_name}")
    r = run_cmd([sys.executable, "-m", "pip", "install", "-q", pip_name or import_name],
                capture=True)
    try:
        __import__(import_name)
        return True
    except ImportError:
        log(f"could not install/import {import_name}")
        return False


def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True,
                              timeout=30).returncode == 0
    except Exception:
        return False