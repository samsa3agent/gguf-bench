"""Model download + llama-server management for bench_gguf.

llama-server (llama.cpp, OpenAI-compatible) is the default engine: it runs
the default model's qwen4exp architecture (llama.cpp >= v1.2.0) and mirrors
Strata's VRAM+DRAM split for big MoE models - non-expert weights on the GPU
(-ngl 999), MoE experts in DRAM (--n-cpu-moe 999), plus the ~14 GB
per-layer token embedding (PLE) table pinned to DRAM (-ot).
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from bench_util import ensure_pkg, has_nvidia_gpu, http_json, log

GITHUB_API = "https://api.github.com"
LLAMA_REPO = "ggml-org/llama.cpp"

def download_gguf(repo: str, filename: str | None, dest: Path) -> Path:
    if not ensure_pkg("huggingface_hub"):
        raise SystemExit("huggingface_hub is required (pip install huggingface_hub)")
    from huggingface_hub import hf_hub_download, list_repo_files

    if not filename:
        files = [f for f in list_repo_files(repo) if f.endswith(".gguf")]
        if not files:
            raise SystemExit(f"no .gguf files found in {repo}")

        def pref(name: str) -> int:
            for i, q in enumerate(["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]):
                if q in name:
                    return i
            return len(["Q4_K_M"])

        filename = sorted(files, key=pref)[0]
        log(f"auto-selected {filename} from {repo}")

    path = hf_hub_download(repo_id=repo, filename=filename,
                           local_dir=str(dest / "models"))
    return Path(path)


def resolve_llama_tag() -> tuple[str, list]:
    """Return (tag, assets). The 'latest' release often carries only a
    nightly-tag.txt pointer (e.g. v1.2.0 -> b13368); follow it."""
    latest = http_json(f"{GITHUB_API}/repos/{LLAMA_REPO}/releases/latest")
    assets = latest.get("assets", [])
    has_binaries = any("bin-" in a["name"] for a in assets)
    if has_binaries:
        return latest["tag_name"], assets
    pointer = next((a for a in assets if a["name"] == "nightly-tag.txt"), None)
    if not pointer:
        raise SystemExit("could not resolve a llama.cpp release with binaries")
    req = urllib.request.Request(pointer["browser_download_url"])
    with urllib.request.urlopen(req, timeout=30) as r:
        tag = r.read().decode().strip()
    rel = http_json(f"{GITHUB_API}/repos/{LLAMA_REPO}/releases/tags/{tag}")
    return tag, rel.get("assets", [])


def pick_llama_asset(assets: list, tag: str) -> str:
    system, machine = platform.system(), platform.machine().lower()
    names = [a["name"] for a in assets]
    gpu = has_nvidia_gpu()

    def find(*patterns):
        for p in patterns:
            for n in names:
                if re.search(p, n):
                    return n
        return None

    if system == "Linux":
        if machine in ("x86_64", "amd64"):
            if gpu:
                n = find(rf"llama-{re.escape(tag)}-bin-ubuntu-cuda-12\..*-x64",
                         rf"llama-{re.escape(tag)}-bin-ubuntu-cuda.*x64")
                if n:
                    return n
            return find(rf"llama-{re.escape(tag)}-bin-ubuntu-x64\.tar\.gz")
        if machine in ("aarch64", "arm64"):
            return find(rf"llama-{re.escape(tag)}-bin-ubuntu-arm64\.tar\.gz")
    elif system == "Darwin":
        return find(rf"llama-{re.escape(tag)}-bin-macos-arm64\.tar\.gz",
                    rf"llama-{re.escape(tag)}-bin-macos.*\.tar\.gz")
    elif system == "Windows":
        if gpu:
            return find(rf"llama-{re.escape(tag)}-bin-win-cuda-12\..*-x64\.zip")
        return find(rf"llama-{re.escape(tag)}-bin-win-cpu-x64\.zip")
    raise SystemExit(f"unsupported platform for llama.cpp auto-download: "
                     f"{system}/{machine} — install llama.cpp manually and "
                     f"put llama-server on PATH")


# Architectures that require a recent llama.cpp build (qwen4exp landed in
# v1.2.0, Dec 2026). Older builds refuse such GGUFs with
# "unknown architecture: ...".
RECENT_ARCHES = ("qwen4exp",)


def llama_binary_supports(exe: Path, arch: str) -> bool:
    """True if the llama-server build knows `arch`. llama-server itself is a
    small stub; the architecture table lives in libllama.so, so check both."""
    candidates = [exe]
    try:
        candidates += sorted(exe.parent.glob("libllama.so*"))
        candidates += sorted(exe.parent.glob("*.dll"))  # windows builds
    except OSError:
        pass
    blob = arch.encode()
    for cand in candidates:
        try:
            if blob in cand.read_bytes():
                return True
        except OSError:
            continue
    return False


def model_arch_hint(path: Path) -> str | None:
    """Cheap GGUF header peek: a RECENT_ARCHES string in the first 2 MB of
    metadata means the model needs a current llama.cpp build."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(2 * 1024 * 1024)
    except OSError:
        return None
    for arch in RECENT_ARCHES:
        if arch.encode() in head:
            return arch
    return None


def resolve_llama_exe(workdir: Path, model_path: Path,
                      override: str | None = None) -> str:
    """Resolve a llama-server that can run the model's architecture."""
    if override:
        exe = Path(override)
        if not exe.exists():
            raise SystemExit(f"--llama-server: not found: {exe}")
        return str(exe)
    arch = model_arch_hint(model_path)
    return ensure_llama_server(workdir / "bin", require_arch=arch)


def ensure_llama_server(dest: Path, require_arch: str | None = None) -> str:
    """Locate a llama-server binary: PATH -> cached download -> download latest.

    require_arch: architecture the binary must support (e.g. "qwen4exp",
    supported since llama.cpp v1.2.0). Cached builds lacking it are skipped
    in favour of a current nightly download.
    """
    def supports(candidate) -> bool:
        if not require_arch:
            return True
        return llama_binary_supports(Path(candidate), require_arch)

    exe = shutil.which("llama-server")
    if exe and supports(exe):
        return exe
    if exe and require_arch:
        log(f"WARNING: llama-server on PATH ({exe}) does not support "
            f"'{require_arch}' (needs llama.cpp >= v1.2.0) — "
            f"downloading a current build instead")
    dest.mkdir(parents=True, exist_ok=True)

    def usable(candidate: Path) -> bool:
        """Actually run --version: some mounts are noexec even when the
        permission bits look fine."""
        try:
            return subprocess.run([str(candidate), "--version"],
                                  capture_output=True, timeout=60).returncode == 0
        except (PermissionError, OSError, subprocess.TimeoutExpired):
            return False

    local = dest / "llama-server"
    if local.exists() and supports(local):
        return str(local)
    # an already-extracted build?
    for cand in dest.rglob("llama-server"):
        if cand.is_file():
            os.chmod(cand, 0o755)
            if supports(cand) and usable(cand):
                return str(cand)

    tag, assets = resolve_llama_tag()
    name = pick_llama_asset(assets, tag)
    url = next(a["browser_download_url"] for a in assets if a["name"] == name)
    log(f"downloading llama.cpp {tag}: {name}")
    archive = dest / name
    urllib.request.urlretrieve(url, archive)

    if name.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        import tarfile
        with tarfile.open(archive) as t:
            try:
                t.extractall(dest, filter="data")  # py>=3.12: safe + keeps +x
            except TypeError:
                t.extractall(dest)
    archive.unlink(missing_ok=True)

    for cand in dest.rglob("llama-server"):
        if cand.is_file():
            os.chmod(cand, 0o755)
            if usable(cand):
                if not supports(cand):
                    raise SystemExit(
                        f"The downloaded llama.cpp build ({tag}) does not "
                        f"support '{require_arch}' — you need llama.cpp "
                        f">= v1.2.0. Point --llama-server at a newer build.")
                return str(cand)
    for cand in dest.rglob("llama-server.exe"):
        if cand.is_file():
            return str(cand)
    raise SystemExit(
        f"llama-server extracted to {dest} but cannot be executed there "
        f"(filesystem may be mounted noexec). Point --workdir at a normal "
        f"directory, e.g. --workdir ~/gguf_bench_work, and re-run.")


def detect_vram_gb() -> float | None:
    """Total VRAM of the first NVIDIA GPU, in GiB (None if no nvidia-smi)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.splitlines()[0].strip()) / 1024
    except Exception:
        pass
    return None


def auto_split_flags(model_path: Path, n_gpu_layers: int | None,
                     n_cpu_moe: int | None):
    """Strata-style VRAM+DRAM split for llama-server. Returns
    (ngl, n_cpu_moe, override_tensor_patterns): attention/shared weights stay
    on the GPU (-ngl 999); MoE experts go to DRAM (--n-cpu-moe 999) when the
    model is larger than VRAM; PLE embedding tables (~14 GB on Qwen4-35B-A3B)
    are pinned to DRAM too — they are plain lookups and must not fight the
    experts for VRAM. The -ot pattern is a regex searched against tensor
    names, so it is harmless on models without PLE tensors."""
    ngl = n_gpu_layers if n_gpu_layers is not None else (
        999 if has_nvidia_gpu() else 0)
    ot: list[str] = []
    if n_gpu_layers is None and n_cpu_moe is None and has_nvidia_gpu():
        vram = detect_vram_gb()
        try:
            size_gb = model_path.stat().st_size / 2 ** 30
        except OSError:
            size_gb = 0
        if vram and size_gb > 0.8 * vram:
            n_cpu_moe = 999
            ot.append("per_layer_token_embd")
            log(f"model ~{size_gb:.0f}GB vs {vram:.0f}GB VRAM — using "
                f"-ngl 999 --n-cpu-moe 999 (non-expert weights on GPU, "
                f"MoE experts + PLE in DRAM)")
    return ngl, n_cpu_moe, ot


class Server:
    """llama.cpp llama-server (OpenAI-compatible). For MoE models bigger than
    VRAM it mirrors Strata's placement: non-expert weights on the GPU
    (-ngl 999), MoE experts in DRAM (--n-cpu-moe), plus the per-layer token
    embedding table (PLE, ~14 GB on Qwen4-35B-A3B) pinned to DRAM via -ot."""

    def __init__(self, model_path: Path, alias: str, port: int, ctx: int,
                 parallel: int, n_gpu_layers: int | None,
                 n_cpu_moe: int | None = None, jinja: bool = True,
                 exe: str | None = None):
        self.model_path = model_path
        self.alias = alias
        self.port = port
        self.ctx = ctx
        self.parallel = parallel
        self.ngl, self.n_cpu_moe, self.ot_overrides = auto_split_flags(
            model_path, n_gpu_layers, n_cpu_moe)
        self.jinja = jinja
        self.exe = exe
        self.proc: subprocess.Popen | None = None
        self.log_path = None
        self.log_file = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, workdir: Path) -> None:
        exe = self.exe or resolve_llama_exe(workdir, self.model_path)
        self.log_path = workdir / "server.log"
        cmd = [exe, "-m", str(self.model_path),
               "--host", "127.0.0.1", "--port", str(self.port),
               "--ctx-size", str(self.ctx), "-ngl", str(self.ngl),
               "--parallel", str(self.parallel), "--alias", self.alias]
        if self.n_cpu_moe:
            cmd += ["--n-cpu-moe", str(self.n_cpu_moe)]
        for pat in self.ot_overrides:
            cmd += ["--override-tensor", pat]
        if self.jinja:
            cmd.append("--jinja")
        log("starting llama-server: " + " ".join(cmd))
        self.log_file = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log_file,
                                     stderr=subprocess.STDOUT)
        # wait for health (big models mmap tens of GB — be patient)
        deadline = time.time() + 900
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        log(f"llama-server ready on port {self.port} "
                            f"(alias '{self.alias}', ngl={self.ngl})")
                        return
            except Exception:
                pass
            if self.proc.poll() is not None:
                tail = ""
                try:
                    tail = (self.log_path).read_text()[-2000:]
                except Exception:
                    pass
                raise SystemExit(f"llama-server exited early:\n{tail}")
            time.sleep(2)
        raise SystemExit("llama-server did not become healthy within 900s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log_file:
            self.log_file.close()
