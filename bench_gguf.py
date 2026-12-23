#!/usr/bin/env python3
"""
bench_gguf.py — benchmark a GGUF model across the full scorecard suite.

Default model: samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF
(a 35B-A3B MoE — too big for VRAM alone, so it is served the Strata way:
weights split across VRAM + DRAM with a hot-expert pool / RAM overflow).

  GENERAL REASONING : GPQA-Diamond, MMLU-Pro, C-Eval, IFBench
  MATHEMATICS       : AIME 2026
  CODING            : LiveCodeBench
  AGENTIC CODING    : Terminal-Bench 2.1, DeepSWE v1.1

Serving (--server, default auto):
  strata  1. an already-running Strata on --strata-port (default 8080)
          2. the `strata` CLI:  strata launch --model-path <dir> --no-tui --yes
          3. Docker:            ghcr.io/niko1221/strata:<tag> with MODEL_PATH
          Strata auto-splits the weights across VRAM+DRAM — the approach this
          benchmark targets. A capability probe then checks which endpoints the
          server exposes (chat / raw completions / tokenize / forced-logprobs);
          MCQ scoring (GPQA, C-Eval) needs tokenize + forced logprobs.
  llama   llama.cpp's llama-server (OpenAI-compatible), with MoE-aware flags.
  external  --base-url http://host:port/v1 [--api-key KEY]: use a server you
          already run (e.g. your own Strata session) and launch nothing.
  auto    strata (as above) -> fall back to llama-server with a warning.

Every harness is pointed at that one endpoint:
  GPQA-Diamond / MMLU-Pro / C-Eval / AIME 2026 -> lm-evaluation-harness via
      the vendored `gguf_backend.py` (gguf_local), which understands the
      modern logprobs.content format of current llama-server builds.
  IFBench       -> allenai/IFBench (generate_responses.py + run_eval.py)
  LiveCodeBench -> LiveCodeBench/LiveCodeBench lcb_runner (OpenAI style)
  Terminal-Bench-> harbor + mini-swe-agent            [requires Docker]
  DeepSWE       -> datacurve pier + mini-swe-agent    [requires Docker]

Usage
  python bench_gguf.py                       # default model, full suite
  python bench_gguf.py --repo <other-repo>   # any HF GGUF repo
  python bench_gguf.py --gguf /path/model.gguf
  python bench_gguf.py --base-url http://127.0.0.1:8080/v1   # your Strata
  HF_TOKEN=*** python bench_gguf.py  # needed for gated GPQA

Results: printed scorecard + <workdir>/results.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so `import gguf_backend` works

GITHUB_API = "https://api.github.com"
LLAMA_REPO = "ggml-org/llama.cpp"

# Default model for this benchmark suite (35B-A3B MoE, Q4_K_M ~36 GB).
DEFAULT_REPO = "samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF"

BENCHMARKS = ["gpqa", "mmlu_pro", "ceval", "aime2026",
              "ifbench", "lcb", "terminal_bench", "deepswe"]

CATEGORIES = [
    ("GENERAL REASONING", ["gpqa", "mmlu_pro", "ceval", "ifbench"]),
    ("MATHEMATICS", ["aime2026"]),
    ("CODING", ["lcb"]),
    ("AGENTIC CODING", ["terminal_bench", "deepswe"]),
]

DISPLAY = {
    "gpqa": "GPQA-Diamond",
    "mmlu_pro": "MMLU-Pro",
    "ceval": "C-Eval",
    "aime2026": "AIME 2026",
    "ifbench": "IFBench",
    "lcb": "LiveCodeBench",
    "terminal_bench": "Terminal-Bench 2.1",
    "deepswe": "DeepSWE v1.1",
}

# Primary metric to report per lm-eval task (fallbacks tried in order).
LM_EVAL_PRIMARY = {
    "gpqa": ["acc,none", "acc_norm,none"],
    "mmlu_pro": ["exact_match,none", "acc,none"],
    "ceval": ["acc,none", "acc_norm,none"],
    "aime2026": ["exact_match,none", "acc,none"],
}


def pick_metric(metrics: dict, name: str):
    """Pick the headline metric from a task/group result dict.

    lm-eval keys metrics as ``<metric>,<filter-or-alias>``; group aggregates
    use the filter name (e.g. ``exact_match,custom-extract`` for MMLU-Pro),
    so exact candidates may miss — fall back to any ``<primary>,*`` variant.
    """
    for cand in LM_EVAL_PRIMARY[name]:
        if cand in metrics and isinstance(metrics[cand], (int, float)):
            return float(metrics[cand]), cand
    primary = LM_EVAL_PRIMARY[name][0].split(",")[0]
    for k, v in metrics.items():
        if (k.startswith(primary + ",") and "stderr" not in k
                and isinstance(v, (int, float))):
            return float(v), k
    return None, None

LM_EVAL_TASKS = {
    "gpqa": ["gpqa_diamond_zeroshot"],
    "mmlu_pro": ["mmlu_pro"],          # group: 14 subjects
    "ceval": ["ceval-valid"],          # group: 52 subjects
    "aime2026": ["aime2026"],          # custom task, written at runtime
}

AIME_YAML = """task: aime2026
dataset_path: MathArena/aime_2026
output_type: generate_until
training_split: train
fewshot_split: train
test_split: train
doc_to_text: "Question: {{problem}}\\nAnswer:"
doc_to_target: "{{answer}}"
process_results: !function utils.process_results
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
generation_kwargs:
  until:
    - "Question:"
    - "</s>"
    - "<|im_end|>"
    - "<|eot_id|>"
  do_sample: false
  temperature: 0.0
  max_gen_toks: {max_gen_toks}
repeats: 1
num_fewshot: 0
metadata:
  version: 0.0
"""

AIME_UTILS = '''"""Scoring for AIME 2026 (integer answers 0-999).

Re-uses lm-eval's AIME answer normalization/equivalence logic shipped with
the `aime` task family; falls back to minimal boxed/last-integer matching if
those internals ever move.
"""
try:
    from lm_eval.tasks.aime.utils import process_results  # noqa: F401
except ImportError:  # pragma: no cover
    import re

    def process_results(doc, results):
        resp = results[0] or ""
        matches = re.findall(r"\\\\boxed\\{(-?\\d+)\\}", resp)
        if not matches:
            matches = re.findall(r"(-?\\d+)\\s*$", resp.strip())
        pred = matches[-1] if matches else resp.strip()
        target = str(doc.get("answer", doc.get("Answer", ""))).strip()
        try:
            ok = int(pred) == int(target)
        except (TypeError, ValueError):
            ok = pred == target
        return {"exact_match": int(ok)}
'''

LCB_WRAPPER = '''"""Registers the locally served model with lcb_runner and runs it.

lcb_runner only knows models registered in lm_styles.LanguageModelStore;
we add an OpenAIChat-style entry at runtime (name from $LCB_MODEL_NAME) so
OpenAIRunner (which uses the openai SDK, honoring OPENAI_BASE_URL) talks to
the Strata / llama-server endpoint.
"""
import datetime
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent / "LiveCodeBench"
sys.path.insert(0, str(REPO))

from lcb_runner.lm_styles import LMStyle, LanguageModel, LanguageModelStore

NAME = os.environ.get("LCB_MODEL_NAME", "local-gguf")
try:
    _lm = LanguageModel(NAME, "LocalGGUF", LMStyle.OpenAIChat,
                        datetime.datetime(2025, 1, 1))
except TypeError:  # not a dataclass in this version
    _lm = LanguageModel()
    _lm.model_name = NAME
    _lm.model_repr = "LocalGGUF"
    _lm.model_style = LMStyle.OpenAIChat
    _lm.release_date = datetime.datetime(2025, 1, 1)
LanguageModelStore[NAME] = _lm

from lcb_runner.runner.main import main

if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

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


def fmt_secs(s: float) -> str:
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


# ---------------------------------------------------------------------------
# model + server management
# ---------------------------------------------------------------------------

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


def ensure_llama_server(dest: Path) -> str:
    exe = shutil.which("llama-server")
    if exe:
        return exe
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
    if local.exists():
        return str(local)
    # an already-extracted build?
    for cand in dest.rglob("llama-server"):
        if cand.is_file():
            os.chmod(cand, 0o755)
            if usable(cand):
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


class Server:
    """llama.cpp llama-server (OpenAI-compatible). For MoE models bigger than
    VRAM it mirrors Strata's placement: non-expert weights on the GPU
    (-ngl 999), MoE experts in DRAM (--n-cpu-moe)."""

    def __init__(self, model_path: Path, alias: str, port: int, ctx: int,
                 parallel: int, n_gpu_layers: int | None,
                 n_cpu_moe: int | None = None, jinja: bool = True):
        self.model_path = model_path
        self.alias = alias
        self.port = port
        self.ctx = ctx
        self.parallel = parallel
        self.ngl = n_gpu_layers if n_gpu_layers is not None else (
            999 if has_nvidia_gpu() else 0)
        self.n_cpu_moe = n_cpu_moe
        self.jinja = jinja
        self.proc: subprocess.Popen | None = None
        self.log_path = None
        self.log_file = None
        # auto MoE split: model larger than VRAM -> keep attention/embeddings
        # on the GPU, put the MoE expert tensors in DRAM (Strata-style split)
        if (n_gpu_layers is None and n_cpu_moe is None
                and has_nvidia_gpu()):
            vram = detect_vram_gb()
            try:
                size_gb = model_path.stat().st_size / 2 ** 30
            except OSError:
                size_gb = 0
            if vram and size_gb > 0.8 * vram:
                self.n_cpu_moe = 999
                log(f"model ~{size_gb:.0f}GB vs {vram:.0f}GB VRAM — using "
                    f"-ngl 999 --n-cpu-moe 999 (non-expert weights on GPU, "
                    f"MoE experts in DRAM)")

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, workdir: Path) -> None:
        exe = ensure_llama_server(workdir / "bin")
        self.log_path = workdir / "server.log"
        cmd = [exe, "-m", str(self.model_path),
               "--host", "127.0.0.1", "--port", str(self.port),
               "--ctx-size", str(self.ctx), "-ngl", str(self.ngl),
               "--parallel", str(self.parallel), "--alias", self.alias]
        if self.n_cpu_moe:
            cmd += ["--n-cpu-moe", str(self.n_cpu_moe)]
        if self.jinja:
            cmd.append("--jinja")
        log("starting llama-server: " + " ".join(cmd))
        self.log_file = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log_file,
                                     stderr=subprocess.STDOUT)
        # wait for health
        deadline = time.time() + 300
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
        raise SystemExit("llama-server did not become healthy within 300s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log_file:
            self.log_file.close()


# ---------------------------------------------------------------------------
# endpoint abstraction: Strata (VRAM+DRAM split) or llama-server
# ---------------------------------------------------------------------------

class Endpoint:
    """A running OpenAI-compatible inference server. Duck-types the
    attributes the benchmark runners use: base_url, alias, port, parallel,
    proc, stop()."""

    def __init__(self, base_url: str, alias: str, port: int, parallel: int,
                 kind: str, proc=None, stop=None):
        self.base_url = base_url.rstrip("/")   # .../v1
        self.alias = alias                     # model name the server expects
        self.port = port
        self.parallel = parallel
        self.kind = kind                       # "strata" | "llama" | "external"
        self.proc = proc
        self._stop = stop

    def stop(self) -> None:
        if self._stop:
            self._stop()


def probe_models(base_url: str, timeout: int = 5) -> list | None:
    """GET {base_url}/models -> list of model ids, or None if unreachable."""
    try:
        req = urllib.request.Request(
            base_url.rstrip("/") + "/models",
            headers={"User-Agent": "bench-gguf/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
        return [m.get("id", "") for m in data.get("data", []) if m.get("id")]
    except Exception:
        return None


def probe_capabilities(base_url: str, model: str, timeout: int = 60) -> dict:
    """Check which API surfaces the server exposes — the harnesses need
    different ones:
      chat completions          -> IFBench, LiveCodeBench, agentic runners
      raw completions           -> lm-eval generate tasks (MMLU-Pro, AIME)
      /tokenize + forced logprobs -> lm-eval MCQ scoring (GPQA, C-Eval)
    """
    caps = {"chat": False, "completions": False, "tokenize": False,
            "forced_logprobs": False}
    try:
        import requests
    except ImportError:
        return caps
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    headers = {}
    if os.environ.get("BENCH_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['BENCH_API_KEY']}"
    try:
        r = requests.post(base_url + "/chat/completions",
                          json={"model": model, "messages": [{"role": "user",
                                "content": "Hi"}], "max_tokens": 1},
                          headers=headers, timeout=timeout)
        caps["chat"] = r.status_code == 200
    except Exception:
        pass
    try:
        r = requests.post(base_url + "/completions",
                          json={"model": model, "prompt": "Hi",
                                "max_tokens": 1},
                          headers=headers, timeout=timeout)
        caps["completions"] = r.status_code == 200
    except Exception:
        pass
    tok_ids = None
    try:
        r = requests.post(root + "/tokenize",
                          json={"content": "The capital of France is",
                                "add_special": False},
                          headers=headers, timeout=timeout)
        if r.status_code == 200:
            tok_ids = r.json().get("tokens")
            caps["tokenize"] = isinstance(tok_ids, list) and len(tok_ids) > 0
    except Exception:
        pass
    if caps["tokenize"] and tok_ids:
        try:
            last = tok_ids[-1]
            r = requests.post(base_url + "/completions",
                              json={"model": model,
                                    "prompt": "The capital of France is",
                                    "max_tokens": 1, "logprobs": 1,
                                    "logit_bias": [[last, 100]]},
                              headers=headers, timeout=timeout)
            if r.status_code == 200:
                content = (r.json().get("choices") or [{}])[0] \
                    .get("logprobs", {}) or {}
                toks = content.get("content") or []
                caps["forced_logprobs"] = (
                    bool(toks) and toks[0].get("id") == last)
        except Exception:
            pass
    return caps


STRATA_IMAGE = "ghcr.io/niko1221/strata"
STRATA_CONTAINER = "strata-bench"
_STRATA_DOCKER_KEY = "bench-strata-local"


def detect_strata_image() -> str | None:
    """Best-effort Docker image tag for the local GPU (NVIDIA detectable;
    for AMD pass --strata-image explicitly, e.g. 0.2.20-rocm-gfx1200)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            major = int(out.stdout.splitlines()[0].split(".")[0])
            return "0.2.20-cuda13" if major >= 580 else "0.2.20-cuda12"
    except Exception:
        pass
    return None


class StrataServer:
    """Serve a GGUF with Strata (https://github.com/Niko1221/Strata) — the
    engine that automatically splits weights across VRAM + DRAM (hot-expert
    VRAM pool + RAM overflow), which is how big MoE models like the default
    35B-A3B (36 GB Q4_K_M) are benchmarked here. OpenAI-compatible API at
    http://127.0.0.1:<port>/v1."""

    def __init__(self, port: int, context: str = "32k", parallel: int = 4,
                 image: str | None = None):
        self.port = port
        self.context = context
        self.parallel = parallel
        self.image = image
        self.proc: subprocess.Popen | None = None
        self.log_file = None
        self.via = None  # "cli" | "docker"

    @staticmethod
    def probe(port: int) -> list | None:
        return probe_models(f"http://127.0.0.1:{port}/v1")

    def _wait_ready(self, timeout: int = 900) -> list:
        deadline = time.time() + timeout
        while time.time() < deadline:
            models = self.probe(self.port)
            if models:
                return models
            time.sleep(3)
        tail = ""
        if self.log_file:
            try:
                tail = Path(self.log_file.name).read_text()[-1500:]
            except Exception:
                pass
        raise SystemExit(f"Strata did not become ready on port {self.port} "
                         f"within {timeout}s.\n{tail}")

    def launch_cli(self, model_dir: Path, workdir: Path) -> Endpoint:
        exe = shutil.which("strata")
        if not exe:
            raise SystemExit(
                "`strata` CLI not found on PATH — install Strata "
                "(https://github.com/Niko1221/Strata), or use --server llama "
                "or --base-url <url-of-your-strata>")
        cmd = [exe, "launch", "--model-path", str(model_dir),
               "--no-tui", "--yes", "--port", str(self.port),
               "--context", self.context, "--parallel", str(self.parallel),
               "--no-api-key"]
        log("launching Strata: " + " ".join(cmd))
        self.log_file = open(workdir / "strata.log", "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log_file,
                                     stderr=subprocess.STDOUT)
        models = self._wait_ready()
        name = models[0]
        log(f"Strata ready on port {self.port} (model '{name}') — weights "
            f"split across VRAM+DRAM automatically")
        self.via = "cli"
        return Endpoint(f"http://127.0.0.1:{self.port}/v1", name, self.port,
                        self.parallel, "strata", proc=self.proc,
                        stop=self._stop)

    def launch_docker(self, model_dir: Path, workdir: Path) -> Endpoint:
        image = self.image or detect_strata_image()
        if not image:
            raise SystemExit(
                "cannot pick a Strata Docker image for this GPU — pass "
                "--strata-image (e.g. 0.2.20-cuda13, 0.2.20-cuda12, "
                "0.2.20-rocm-gfx1200; see "
                "https://github.com/Niko1221/Strata/blob/main/docs/DOCKER.md)")
        model_dir = model_dir.resolve()
        os.environ["BENCH_API_KEY"] = _STRATA_DOCKER_KEY
        run_cmd(["docker", "rm", "-f", STRATA_CONTAINER], capture=True)
        cmd = ["docker", "run", "-d", "--name", STRATA_CONTAINER,
               "--gpus", "all",
               "-p", f"127.0.0.1:{self.port}:8080",
               "--ulimit", "memlock=-1:-1", "--shm-size", "2g",
               "--stop-timeout", "120",
               "-v", "strata-bench-data:/data",
               "-v", f"{model_dir}:/models:ro",
               "-e", "MODEL_PATH=/models",
               "-e", "API_KEY=" + _STRATA_DOCKER_KEY,
               f"{STRATA_IMAGE}:{image}"]
        log("launching Strata via Docker: " + " ".join(cmd))
        r = run_cmd(cmd, capture=True)
        if r.returncode != 0:
            raise SystemExit(f"docker run failed:\n{r.stdout}\n{r.stderr}")
        models = self._wait_ready()
        name = models[0]
        log(f"Strata (docker) ready on port {self.port} (model '{name}')")
        self.via = "docker"
        return Endpoint(f"http://127.0.0.1:{self.port}/v1", name, self.port,
                        self.parallel, "strata", stop=self._stop)

    def _stop(self) -> None:
        try:
            if self.via == "docker":
                run_cmd(["docker", "stop", STRATA_CONTAINER], capture=True,
                        timeout=150)
                run_cmd(["docker", "rm", STRATA_CONTAINER], capture=True)
            else:
                run_cmd(["strata", "launch", "--stop"], capture=True)
                if self.proc and self.proc.poll() is None:
                    self.proc.terminate()
        except Exception:
            pass
        if self.log_file:
            self.log_file.close()


def resolve_endpoint(args, model_path: Path, alias: str, workdir: Path):
    """Pick (or launch) the inference server and return an Endpoint.

    Order: --base-url (external) -> running Strata -> Strata CLI -> Strata
    Docker -> llama-server (auto only; --server strata fails instead)."""
    if args.base_url:
        base = args.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        models = probe_models(base)
        if models is None:
            raise SystemExit(
                f"no OpenAI-compatible server answering at {base} — start "
                f"Strata (or any llama.cpp-style server) first, or drop "
                f"--base-url to let this script launch one")
        name = args.alias or models[0]
        port = args.port if args.port != 8391 else (
            int(base.rsplit(":", 1)[1].split("/")[0]) if ":" in base else 80)
        log(f"using external server {base} (model '{name}')")
        return Endpoint(base, name, port, args.parallel, "external")

    if args.server in ("auto", "strata"):
        models = StrataServer.probe(args.strata_port)
        if models:
            name = args.alias or models[0]
            log(f"found a running Strata on port {args.strata_port} "
                f"(model '{name}')")
            return Endpoint(f"http://127.0.0.1:{args.strata_port}/v1", name,
                            args.strata_port, args.strata_parallel, "strata")
        s = StrataServer(args.strata_port, args.strata_context,
                         args.strata_parallel, args.strata_image)
        if shutil.which("strata"):
            return s.launch_cli(model_path.parent, workdir)
        if docker_available():
            return s.launch_docker(model_path.parent, workdir)
        if args.server == "strata":
            raise SystemExit(
                "no Strata available: install the Strata CLI "
                "(https://github.com/Niko1221/Strata) or Docker, or run with "
                "--server llama / --base-url <url-of-your-strata>")
        log("WARNING: Strata unavailable (no CLI, no Docker) — falling back "
            "to llama-server")

    server = Server(model_path, alias, args.port, args.ctx_size,
                    args.parallel, args.n_gpu_layers,
                    n_cpu_moe=args.n_cpu_moe, jinja=not args.no_jinja)
    server.start(workdir)
    return Endpoint(server.base_url, alias, args.port, args.parallel,
                    "llama", proc=server.proc, stop=server.stop)


# ---------------------------------------------------------------------------
# lm-eval family: GPQA-Diamond, MMLU-Pro, C-Eval, AIME 2026
# ---------------------------------------------------------------------------

def write_aime_task(workdir: Path, max_gen_toks: int) -> Path:
    task_dir = workdir / "tasks" / "aime2026"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "aime2026.yaml").write_text(
        AIME_YAML.replace("{max_gen_toks}", str(max_gen_toks)))
    (task_dir / "utils.py").write_text(AIME_UTILS)
    return workdir / "tasks"


def run_lm_eval_benchmarks(names, server, args) -> dict:
    out = {}
    if not ensure_pkg("lm_eval"):
        return {n: {"status": "error",
                    "error": "lm-eval is not installed and could not be"}
                for n in names}
    import gguf_backend  # registers the "gguf_local" model
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager

    # MMLU-Pro's dataset format needs datasets>=4 ('List' features); the LCB
    # phase later downgrades to <4 for its script-based datasets. Re-check at
    # phase start so runs in any order (or re-run in the same env) are safe.
    # NB: check via package metadata, not `import datasets` — importing would
    # pin the old version in sys.modules before the upgrade takes effect.
    try:
        from importlib.metadata import version as _pkg_version
        if int(_pkg_version("datasets").split(".")[0]) < 4:
            log("datasets<4 detected — upgrading to >=4 for lm-eval tasks")
            run_cmd([sys.executable, "-m", "pip", "install", "-q",
                     "datasets>=4"], capture=True)
    except Exception:
        pass

    include = None
    if "aime2026" in names:
        include = str(write_aime_task(Path(args.workdir), args.max_gen_toks))
    tm = TaskManager(include_path=[include] if include else None,
                     include_defaults=True)

    for name in names:
        t0 = time.time()
        tasks = LM_EVAL_TASKS[name]
        log(f"running lm-eval: {', '.join(tasks)} (limit={args.limit})")
        try:
            res = simple_evaluate(
                model="gguf_local",
                model_args={"base_url": server.base_url,
                            "model": server.alias,
                            "parallel": server.parallel,
                            "max_gen_toks": args.max_gen_toks,
                            # generate_until tasks (MMLU-Pro CoT, AIME) can
                            # need many minutes per request on CPU — the
                            # backend default (300s) is too short.
                            "timeout": args.lm_timeout,
                            **({"api_key": args.api_key}
                               if getattr(args, "api_key", None) else {})},
                tasks=tasks,
                limit=args.limit,
                task_manager=tm,
                log_samples=False,
                verbosity="WARN",
            )
            group = tasks[0]  # group/task results are keyed by top-level name
            metrics = res["results"].get(group, {})
            score, metric = pick_metric(metrics, name)
            if score is None:
                numeric = {k: v for k, v in metrics.items()
                           if isinstance(v, (int, float))}
                if numeric:
                    metric = next(iter(numeric))
                    score = float(numeric[metric])
            out[name] = {"status": "ok", "score": score, "metric": metric,
                         "tasks": tasks, "limit": args.limit,
                         "secs": round(time.time() - t0, 1)}
        except Exception as e:
            msg = str(e)
            if "gated" in msg.lower():
                msg += (" — this dataset is gated: accept the terms on the "
                        "Hugging Face dataset page and set HF_TOKEN")
            out[name] = {"status": "error", "error": msg[:500],
                         "secs": round(time.time() - t0, 1)}
    return out


# ---------------------------------------------------------------------------
# IFBench (allenai/IFBench)
# ---------------------------------------------------------------------------

def run_ifbench(server, args) -> dict:
    t0 = time.time()
    workdir = Path(args.workdir)
    repo = workdir / "harnesses" / "IFBench"
    try:
        if not repo.exists():
            run_cmd(["git", "clone", "--depth", "1",
                     "https://github.com/allenai/IFBench", repo], capture=True)
        for pkg in ["absl", "langdetect", "nltk", "immutabledict", "spacy",
                    "emoji", "syllapy", "pydantic_settings", "httpx", "tqdm"]:
            if not ensure_pkg(pkg, pkg.replace("_", "-")):
                return {"status": "error",
                        "error": f"missing dependency: {pkg}"}

        input_file = repo / "data" / "IFBench_test.jsonl"
        if args.limit:  # smoke mode: truncated, non-comparable subset
            trunc = workdir / "ifbench_test_head.jsonl"
            with open(input_file) as fin, open(trunc, "w") as fout:
                for i, line in enumerate(fin):
                    if i >= args.limit:
                        break
                    fout.write(line)
            input_file = trunc
        max_tokens = args.ifbench_max_tokens

        out_jsonl = workdir / "ifbench-responses.jsonl"
        gen_cmd = [sys.executable, "generate_responses.py",
                   "--api-base", server.base_url,
                   "--model", server.alias,
                   "--input-file", str(input_file),
                   "--output-file", str(out_jsonl),
                   "--workers", str(args.workers),
                   "--max-tokens", str(max_tokens), "--seed", "42"]
        if getattr(args, "api_key", None):
            gen_cmd += ["--api-key", args.api_key]
        gen = run_cmd(gen_cmd, cwd=repo, timeout=args.timeout)
        if gen.returncode != 0 or not out_jsonl.exists():
            return {"status": "error",
                    "error": "IFBench generation failed (see log above)"}

        ev = run_cmd([sys.executable, "run_eval.py",
                      f"--input_data={input_file}",
                      f"--input_response_data={out_jsonl}",
                      f"--output_dir={repo / 'eval'}"],
                     cwd=repo, timeout=args.timeout)
        # parse strict accuracy
        stem = out_jsonl.stem.replace("-responses", "")
        strict_file = repo / "eval" / f"{stem}-eval_results_strict.jsonl"
        score = None
        if strict_file.exists():
            flags = [json.loads(l).get("follow_all_instructions")
                     for l in open(strict_file) if l.strip()]
            if flags:
                score = sum(1 for f in flags if f) / len(flags)
        if ev.returncode != 0 and score is None:
            return {"status": "error", "error": "IFBench evaluation failed"}
        return {"status": "ok" if score is not None else "error",
                "score": score, "metric": "strict_accuracy",
                "note": "smoke/limit mode — not leaderboard-comparable"
                        if args.limit else None,
                "secs": round(time.time() - t0, 1)}
    except Exception as e:
        return {"status": "error", "error": str(e)[:500],
                "secs": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# LiveCodeBench
# ---------------------------------------------------------------------------

def run_lcb(server, args) -> dict:
    t0 = time.time()
    workdir = Path(args.workdir)
    repo = workdir / "harnesses" / "LiveCodeBench"
    try:
        if not repo.exists():
            run_cmd(["git", "clone", "--depth", "1",
                     "https://github.com/LiveCodeBench/LiveCodeBench", repo],
                    capture=True)
        wrapper = workdir / "harnesses" / "lcb_local.py"
        wrapper.write_text(LCB_WRAPPER)

        for pkg in ["openai", "datasets", "tqdm", "numpy"]:
            if not ensure_pkg(pkg):
                return {"status": "error", "error": f"missing dependency: {pkg}"}
        # LCB's livecodebench datasets are script-based; datasets>=4 removed
        # script loading — keep LCB's supported range (>=3.2,<4).
        try:
            from importlib.metadata import version as _pkg_version
            if int(_pkg_version("datasets").split(".")[0]) >= 4:
                log("datasets>=4 detected — downgrading to <4 for LCB's "
                    "script-based datasets")
                run_cmd([sys.executable, "-m", "pip", "install", "-q",
                         "datasets>=3.2.0,<4"], capture=True)
        except Exception:
            pass
        # lcb_runner.prompts imports HUMAN_PROMPT/AI_PROMPT, removed in
        # anthropic>=1.0 — LCB pins anthropic>=0.42.0; keep the old API.
        try:
            from anthropic import HUMAN_PROMPT  # noqa: F401
        except ImportError:
            run_cmd([sys.executable, "-m", "pip", "install", "-q",
                     "anthropic>=0.42.0,<1.0.0"], capture=True)
        if not ensure_pkg("anthropic"):
            return {"status": "error", "error": "missing dependency: anthropic"}
        if not ensure_pkg("torch"):  # parser.py imports torch unconditionally
            return {"status": "error",
                    "error": "torch is required by lcb_runner (pip install torch)"}

        cmd = [sys.executable, str(wrapper),
               "--model", server.alias, "--scenario", "codegeneration",
               "--n", str(args.lcb_n), "--openai_timeout", "300",
               "--max_tokens", str(args.lcb_max_tokens)]
        if args.lcb_debug:
            cmd.append("--debug")
        if args.lcb_release:
            cmd += ["--release_version", args.lcb_release]
        if args.lcb_start:
            cmd += ["--start_date", args.lcb_start]
        if args.lcb_end:
            cmd += ["--end_date", args.lcb_end]
        if args.lcb_evaluate:
            cmd.append("--evaluate")
            # LCB runs test cases in-process (signal timeouts + captured
            # stdio) — no Docker needed, but model-generated code executes
            # on this machine, so only evaluate in a trusted environment.
            log("note: LCB evaluation executes model-generated code locally "
                "(LCB's in-process design) — trusted environments only")

        env = dict(os.environ)
        # lcb_runner's OpenAIRunner builds its client from OPENAI_KEY; the
        # openai SDK honors OPENAI_BASE_URL — both point at llama-server.
        env.update({"OPENAI_BASE_URL": server.base_url,
                    "OPENAI_API_KEY": _api_key(args),
                    "OPENAI_KEY": _api_key(args),
                    "LCB_MODEL_NAME": server.alias,
                    "PYTHONPATH": str(repo)})
        # lcb_runner resolves few-shot prompt files relative to CWD, so it
        # must run from the repo root (its output/ lands there too).
        r = run_cmd(cmd, cwd=repo, env=env, timeout=args.timeout)
        if r.returncode != 0:
            return {"status": "error",
                    "error": "LiveCodeBench run failed (see log above)"}

        # best-effort pass@1 extraction
        score = None
        for j in sorted((repo / "output").rglob("*eval*.json")):
            try:
                data = json.loads(j.read_text())
            except Exception:
                continue
            stack = [data]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    for k, v in cur.items():
                        if "pass@1" in str(k) or "pass1" in str(k):
                            if isinstance(v, (int, float)):
                                score = float(v)
                        stack.append(v)
                elif isinstance(cur, list):
                    stack.extend(cur)
            if score is not None:
                break
        return {"status": "ok", "score": score,
                "metric": "pass@1" if score is not None else None,
                "note": None if score is not None
                        else f"generation done; see {repo/'output'}",
                "secs": round(time.time() - t0, 1)}
    except Exception as e:
        return {"status": "error", "error": str(e)[:500],
                "secs": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# agentic: Terminal-Bench 2.1 (harbor) + DeepSWE v1.1 (pier) — need Docker
# ---------------------------------------------------------------------------

def run_terminal_bench(server, args) -> dict:
    t0 = time.time()
    dataset = args.tb_dataset
    manual = (f"harbor run -d {dataset} -a mini-swe-agent "
              f"-m openai/{server.alias} --base-url {server.base_url} "
              f"--n-concurrent 4")
    if not docker_available():
        return {"status": "skipped",
                "reason": "Docker not available (Terminal-Bench tasks run in "
                          "containers)", "manual_command": manual}
    try:
        for pkg, pipname in [("harbor", "harbor"),
                             ("mini_swe_agent", "mini-swe-agent")]:
            if not ensure_pkg(pkg, pipname):
                return {"status": "error", "error": f"missing dependency: {pipname}"}
        env = dict(os.environ)
        env.update({"OPENAI_BASE_URL": server.base_url,
                    "OPENAI_API_KEY": _api_key(args)})
        r = run_cmd(["harbor", "run", "-d", dataset, "-a", "mini-swe-agent",
                     "-m", f"openai/{server.alias}",
                     "--base-url", server.base_url, "--n-concurrent", "4"],
                    env=env, timeout=args.timeout, capture=True)
        m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*resolved", r.stdout or "")
        score = float(m.group(1)) / 100 if m else None
        return {"status": "ok" if score is not None else "ran",
                "score": score, "metric": "resolved_rate" if score is not None
                else None,
                "note": None if score is not None
                        else "harbor finished; parse its job output for the "
                             "resolved rate",
                "secs": round(time.time() - t0, 1)}
    except Exception as e:
        # NOTE: this error dict must include "manual_command": manual,
        return {"status": "error", "error": str(e)[:500],
                "manual_command": manual,
                "secs": round(time.time() - t0, 1)}


def run_deepswe(server, args) -> dict:
    t0 = time.time()
    workdir = Path(args.workdir)
    repo = workdir / "harnesses" / "deep-swe"
    manual = (f"pier run -p {repo/'tasks'} -a mini-swe-agent "
              f"-m openai/{server.alias} --base-url {server.base_url}")
    if not docker_available():
        return {"status": "skipped",
                "reason": "Docker not available (DeepSWE tasks run in "
                          "containers)", "manual_command": manual}
    try:
        if not repo.exists():
            run_cmd(["git", "clone", "--depth", "1",
                     "https://github.com/datacurve-ai/deep-swe", repo],
                    capture=True)
        if not ensure_pkg("pier", "datacurve-pier"):
            return {"status": "error", "error": "datacurve-pier install failed"}
        if not ensure_pkg("mini_swe_agent", "mini-swe-agent"):
            return {"status": "error", "error": "mini-swe-agent install failed"}

        run_dir = workdir / "deepswe-run"
        run_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update({"OPENAI_BASE_URL": server.base_url,
                    "OPENAI_API_KEY": _api_key(args)})
        r = run_cmd(["pier", "run", "-p", str(repo / "tasks"),
                     "-a", "mini-swe-agent", "-m", f"openai/{server.alias}",
                     "--base-url", server.base_url],
                    cwd=run_dir, env=env, timeout=args.timeout, capture=True)
        # pier writes jobs/<ts>/<trial>/verifier/reward.json
        rewards = []
        for rj in run_dir.rglob("verifier/reward.json"):
            try:
                d = json.loads(rj.read_text())
                if isinstance(d.get("reward"), (int, float)):
                    rewards.append(float(d["reward"]))
            except Exception:
                pass
        score = sum(rewards) / len(rewards) if rewards else None
        return {"status": "ok" if score is not None else "ran",
                "score": score,
                "metric": "mean_reward" if score is not None else None,
                "note": None if score is not None
                        else f"pier finished ({len(rewards)} reward files "
                             f"found); see {run_dir}",
                "secs": round(time.time() - t0, 1)}
    except Exception as e:
        return {"status": "error", "error": str(e)[:500],
                "secs": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def summarize(model_name: str, results: dict, path: Path) -> None:
    lines = ["", "=" * 62, f"RESULTS: {model_name}", "=" * 62]
    if results.get("server"):
        lines.append(f"server: {results['server']} @ {results.get('base_url', '')}"
                     f" (model '{results.get('alias', '')}')")
    for category, keys in CATEGORIES:
        lines.append(f"\n{category}")
        for k in keys:
            r = results.get(k)
            if r is None:
                continue
            if r.get("status") == "ok" and r.get("score") is not None:
                val = f"{r['score'] * 100:.2f}" if r["score"] <= 1 else f"{r['score']:.2f}"
                lines.append(f"  {DISPLAY[k]:<18} {val:>7}  ({r.get('metric')})")
            elif r.get("status") == "skipped":
                lines.append(f"  {DISPLAY[k]:<18} skipped — {r.get('reason')}")
            elif r.get("status") == "ran":
                lines.append(f"  {DISPLAY[k]:<18} ran — {r.get('note')}")
            else:
                lines.append(f"  {DISPLAY[k]:<18} FAILED — "
                             f"{str(r.get('error'))[:80]}")
    text = "\n".join(lines)
    print(text)
    path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nfull results written to {path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--repo", default=DEFAULT_REPO,
                     help=f"Hugging Face repo (default: {DEFAULT_REPO})")
    src.add_argument("--gguf", help="path to a local .gguf file (skip download)")
    ap.add_argument("--file", help="specific filename within --repo "
                                   "(default: preferred quant, e.g. Q4_K_M)")
    ap.add_argument("--benchmarks", default="all",
                    help="comma list of: " + ",".join(BENCHMARKS) + ", or 'all'")
    ap.add_argument("--limit", type=int, default=None,
                    help="limit docs per lm-eval task / truncate IFBench "
                         "(smoke mode — scores are NOT leaderboard-comparable)")
    ap.add_argument("--port", type=int, default=8391,
                    help="llama-server port (fallback server)")
    ap.add_argument("--server", choices=["auto", "strata", "llama"],
                    default="auto",
                    help="inference server: 'strata' (VRAM+DRAM split; auto-"
                         "launch CLI or Docker), 'llama' (llama.cpp), or "
                         "'auto' (try Strata, fall back to llama-server)")
    ap.add_argument("--base-url", default=None,
                    help="use an already-running OpenAI-compatible server "
                         "(e.g. your own Strata session), e.g. "
                         "http://127.0.0.1:8080/v1 — nothing is launched")
    ap.add_argument("--api-key", default=None,
                    help="API key for --base-url / keyed Strata servers")
    ap.add_argument("--strata-port", type=int, default=8080,
                    help="Strata API port (default 8080)")
    ap.add_argument("--strata-context", default="32k",
                    help="Strata context window (e.g. 32k, 64k, 128k)")
    ap.add_argument("--strata-parallel", type=int, default=4,
                    help="Strata parallel slots")
    ap.add_argument("--strata-image", default=None,
                    help="Strata Docker image tag (e.g. 0.2.20-cuda13; "
                         "auto-detected for NVIDIA otherwise)")
    ap.add_argument("--ctx-size", type=int, default=32768)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--n-gpu-layers", type=int, default=None,
                    help="layers offloaded to GPU (default: auto — all with "
                         "NVIDIA GPU, else 0)")
    ap.add_argument("--n-cpu-moe", type=int, default=None,
                    help="llama-server: keep N layers' MoE experts in DRAM "
                         "(Strata-style split; auto-enabled when the model "
                         "is larger than VRAM)")
    ap.add_argument("--max-gen-toks", type=int, default=16384,
                    help="max generation tokens for lm-eval generate tasks "
                         "(AIME); keep <= ctx-size")
    ap.add_argument("--lm-timeout", type=int, default=3600,
                    help="per-request HTTP timeout (seconds) for lm-eval; "
                         "generate_until tasks can need many minutes on CPU")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel generation workers (IFBench)")
    ap.add_argument("--ifbench-max-tokens", type=int, default=4096,
                    help="max tokens per IFBench response")
    ap.add_argument("--timeout", type=int, default=60 * 60 * 24,
                    help="per-benchmark timeout in seconds")
    ap.add_argument("--workdir", default="./gguf_bench_work")
    ap.add_argument("--alias", default=None,
                    help="llama-server model alias (default: from filename)")
    ap.add_argument("--no-jinja", action="store_true",
                    help="disable --jinja chat template on llama-server")
    ap.add_argument("--keep-server", action="store_true",
                    help="leave llama-server running after the run")
    ap.add_argument("--tb-dataset", default="terminal-bench/terminal-bench@2.1",
                    help="harbor dataset spec for Terminal-Bench")
    ap.add_argument("--lcb-n", type=int, default=10,
                    help="LiveCodeBench samples per problem (pass@1 needs n>1)")
    ap.add_argument("--lcb-start", default=None, help="LCB window start (YYYY-MM-DD)")
    ap.add_argument("--lcb-end", default=None, help="LCB window end (YYYY-MM-DD)")
    ap.add_argument("--lcb-evaluate", action="store_true",
                    help="run LiveCodeBench evaluation (needs Docker)")
    ap.add_argument("--lcb-debug", action="store_true",
                    help="LCB debug mode: only the first 15 problems")
    ap.add_argument("--lcb-max-tokens", type=int, default=2000,
                    help="LCB max tokens per generation (LCB default: 2000)")
    ap.add_argument("--lcb-release", default=None,
                    help="LCB release_version (e.g. release_latest, v1, v2...)")
    args = ap.parse_args()

    if args.benchmarks != "all":
        names = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        unknown = [b for b in names if b not in BENCHMARKS]
        if unknown:
            ap.error(f"unknown benchmarks: {unknown}; choose from {BENCHMARKS}")
    else:
        names = list(BENCHMARKS)

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    # 1. model
    if args.gguf:
        model_path = Path(args.gguf).expanduser().resolve()
        if not model_path.exists():
            ap.error(f"--gguf file not found: {model_path}")
        model_name = model_path.stem
    else:
        free_gb = shutil.disk_usage(workdir).free / 2 ** 30
        if free_gb < 50:
            log(f"WARNING: only {free_gb:.0f}GB free in {workdir} — the "
                f"default model is ~36GB (Q4_K_M)")
        model_path = download_gguf(args.repo, args.file, workdir)
        model_name = args.repo

    alias = args.alias or re.sub(r"[^A-Za-z0-9_.-]", "-",
                                 model_path.stem)[:64] or "gguf-model"

    # 2. server — Strata (VRAM+DRAM split) preferred, llama-server fallback
    args.api_key = args.api_key or os.environ.get("BENCH_API_KEY")
    endpoint = resolve_endpoint(args, model_path, alias, workdir)
    if args.api_key:
        os.environ.setdefault("BENCH_API_KEY", args.api_key)
    results: dict = {"model": model_name, "model_path": str(model_path),
                     "alias": endpoint.alias, "server": endpoint.kind,
                     "base_url": endpoint.base_url, "port": endpoint.port,
                     "ctx_size": args.ctx_size,
                     "timestamp": datetime.datetime.now().isoformat(),
                     "limit": args.limit}
    log(f"server: {endpoint.kind} at {endpoint.base_url} "
        f"(model '{endpoint.alias}')")

    # capability probe — warns which harnesses the endpoint can/cannot serve
    caps = probe_capabilities(endpoint.base_url, endpoint.alias)
    results["capabilities"] = caps
    log("endpoint capabilities: "
        + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in caps.items()))
    if not caps["forced_logprobs"]:
        log("WARNING: this endpoint lacks llama.cpp-style forced logprobs — "
            "MCQ benchmarks (gpqa, ceval) will fail. Generative benchmarks "
            "(mmlu_pro, aime2026, ifbench, lcb, agentic) still run. Re-run "
            "with --server llama for full coverage.")
    if not caps["completions"]:
        log("WARNING: no raw /v1/completions — lm-eval tasks (all four) "
            "will fail; chat-based benchmarks may still work.")

    try:
        # 3. benchmarks
        lm_names = [n for n in names if n in LM_EVAL_TASKS]
        if lm_names:
            results.update(run_lm_eval_benchmarks(lm_names, endpoint, args))
        if "ifbench" in names:
            results["ifbench"] = run_ifbench(endpoint, args)
        if "lcb" in names:
            results["lcb"] = run_lcb(endpoint, args)
        if "terminal_bench" in names:
            results["terminal_bench"] = run_terminal_bench(endpoint, args)
        if "deepswe" in names:
            results["deepswe"] = run_deepswe(endpoint, args)
    finally:
        if not args.keep_server:
            endpoint.stop()
        else:
            log(f"keeping {endpoint.kind} server running at "
                f"{endpoint.base_url} (model '{endpoint.alias}')")

    # 4. summary
    out_path = Path(workdir) / "results.json"
    summarize(model_name, results, out_path)


if __name__ == "__main__":
    main()