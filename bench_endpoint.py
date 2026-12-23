"""Endpoint abstraction: the OpenAI-compatible server the harnesses use.

llama-server (bench_server) is the default. Strata is opt-in (--server
strata) for models in its pinned catalog; a custom re-quantization like the
default model is refused by Strata ("this is not a model Strata knows") and
the run stops with an explanation.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from bench_server import Server, auto_split_flags, resolve_llama_exe
from bench_util import docker_available, has_nvidia_gpu, log, run_cmd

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
        self.kind = kind                       # "strata" | "llama" | "llama-docker" | "external"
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
_STRATA_DOCKER_KEY = "***"

# Strata refuses GGUFs that are not one of its pinned model builds (custom
# re-quantizations / distills of Qwen4, unknown architectures, ...). When it
# says so, there is nothing to configure around — the harness falls back to
# llama-server, which does support those models.
STRATA_REJECT_PATTERNS = (
    "cannot be used as they are",
    "not a model strata knows",
    "choose the matching model",
    "unrecognized_or_unsupported_model_variant",
    "unsupported_or_missing_architecture",
    "unsupported_architecture",
    "missing_or_unexpected_expert_quantization",
)


def strata_refused(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in STRATA_REJECT_PATTERNS)


class StrataRejected(Exception):
    """Strata does not support this model file (not in its catalog)."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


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
            # Strata may exit immediately when it refuses the model files —
            # surface that right away instead of polling for the full timeout
            if self.proc is not None and self.proc.poll() is not None:
                tail = ""
                if self.log_file:
                    try:
                        tail = Path(self.log_file.name).read_text()[-2000:]
                    except Exception:
                        pass
                if strata_refused(tail):
                    raise StrataRejected(tail.strip())
                if self.proc.returncode not in (0, None):
                    raise SystemExit(
                        f"Strata exited early (code {self.proc.returncode}):\n{tail}")
                # exit code 0: possibly daemonized — keep waiting for the port
            time.sleep(3)
        tail = ""
        if self.log_file:
            try:
                tail = Path(self.log_file.name).read_text()[-1500:]
            except Exception:
                pass
        raise SystemExit(f"Strata did not become ready on port {self.port} "
                         f"within {timeout}s.\n{tail}")

    def launch_cli(self, model_file: Path, workdir: Path) -> Endpoint:
        exe = shutil.which("strata")
        if not exe:
            raise SystemExit(
                "`strata` CLI not found on PATH — install Strata "
                "(https://github.com/Niko1221/Strata), or use --server llama "
                "or --base-url <url-of-your-strata>")
        # Strata accepts a single .gguf file as --model-path (cleaner than
        # handing it the folder, which may hold other files)
        cmd = [exe, "launch", "--model-path", str(model_file),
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


LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp"
LLAMA_CONTAINER = "llama-bench"


def launch_llama_docker(model_path: Path, alias: str, args,
                        workdir: Path) -> Endpoint:
    """Last-resort llama-server: the official llama.cpp Docker image (keeps
    up to date — qwen4exp needs >= v1.2.0). Same VRAM+DRAM split flags."""
    ngl, n_cpu_moe, ot = auto_split_flags(model_path, args.n_gpu_layers,
                                          args.n_cpu_moe)
    gpu = has_nvidia_gpu()
    image = args.llama_image or ("server-cuda" if gpu else "server")
    model_dir = model_path.resolve().parent
    run_cmd(["docker", "rm", "-f", LLAMA_CONTAINER], capture=True)
    cmd = ["docker", "run", "-d", "--name", LLAMA_CONTAINER]
    if gpu:
        cmd += ["--gpus", "all"]
    cmd += ["-p", f"127.0.0.1:{args.port}:8080",
            "-v", f"{model_dir}:/models:ro",
            f"{LLAMA_IMAGE}:{image}",
            "-m", f"/models/{model_path.name}",
            "--host", "0.0.0.0", "--port", "8080",
            "--ctx-size", str(args.ctx_size),
            "-ngl", str(ngl),
            "--parallel", str(args.parallel), "--alias", alias]
    if n_cpu_moe:
        cmd += ["--n-cpu-moe", str(n_cpu_moe)]
    for pat in ot:
        cmd += ["--override-tensor", pat]
    if not args.no_jinja:
        cmd.append("--jinja")
    log("starting llama-server via Docker: " + " ".join(cmd))
    r = run_cmd(cmd, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"docker run failed:\n{r.stdout}\n{r.stderr}")
    # wait for health (image pull + big-model load can be slow)
    deadline = time.time() + 900
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{args.port}/health", timeout=2) as resp:
                if resp.status == 200:
                    log(f"llama-server (docker) ready on port {args.port}")
                    return Endpoint(f"http://127.0.0.1:{args.port}/v1", alias,
                                    args.port, args.parallel, "llama-docker",
                                    stop=lambda: (
                                        run_cmd(["docker", "stop", LLAMA_CONTAINER],
                                                capture=True, timeout=150),
                                        run_cmd(["docker", "rm", LLAMA_CONTAINER],
                                                capture=True)))
        except Exception:
            pass
        time.sleep(3)
    out = run_cmd(["docker", "logs", "--tail", "40", LLAMA_CONTAINER],
                  capture=True)
    raise SystemExit(f"llama-server (docker) did not become healthy within "
                     f"900s:\n{out.stdout}")


def strata_refusal_message(exc: "StrataRejected") -> str:
    return (
        "Strata cannot run this model file. Strata only serves its catalog of\n"
        "pinned Qwen4 builds (official .strata tiers; Unsloth UD / ISTA /\n"
        "UkisAI GSQ-RCO GGUF sets) — a custom single-file re-quantization\n"
        "(like this Q4_K_M coding distill) is not in that catalog, and no\n"
        "flag or rename changes that. Strata said:\n\n"
        f"  {exc.detail}\n\n"
        "llama-server — the default --server — runs this file instead, with\n"
        "the same VRAM+DRAM split (qwen4exp supported since llama.cpp\n"
        "v1.2.0). To benchmark this exact file inside Strata, pick a\n"
        "Qwen4-35B-A3B build from plain `strata launch` and use\n"
        "--base-url http://127.0.0.1:8080/v1.")


def resolve_endpoint(args, model_path: Path, alias: str, workdir: Path):
    """Pick (or launch) the inference server and return an Endpoint.

    Default (llama): llama-server with the Strata-style VRAM+DRAM split —
    runs the default model's qwen4exp architecture. --server strata uses
    Strata, which only serves models in its pinned catalog; a refusal is
    reported and the run stops. --base-url uses an already-running server
    (llama-server or Strata), nothing launched."""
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
        log(f"using external server {base} (model {name})")
        return Endpoint(base, name, port, args.parallel, "external")

    if args.server == "strata":
        models = StrataServer.probe(args.strata_port)
        if models:
            name = args.alias or models[0]
            log(f"found a running Strata on port {args.strata_port} "
                f"(model {name})")
            return Endpoint(f"http://127.0.0.1:{args.strata_port}/v1", name,
                            args.strata_port, args.strata_parallel, "strata")
        s = StrataServer(args.strata_port, args.strata_context,
                         args.strata_parallel, args.strata_image)
        try:
            if shutil.which("strata"):
                return s.launch_cli(model_path, workdir)
            if docker_available():
                return s.launch_docker(model_path.parent, workdir)
            raise SystemExit(
                "no Strata available: install the Strata CLI "
                "(https://github.com/Niko1221/Strata) or Docker, or drop "
                "--server strata to use llama-server (the default)")
        except StrataRejected as exc:
            raise SystemExit(strata_refusal_message(exc))

    # llama-server (default)
    try:
        exe = resolve_llama_exe(workdir, model_path, args.llama_server)
    except SystemExit as exc:
        if docker_available() and not args.llama_server:
            log(f"llama.cpp binary unavailable ({exc}) — trying the Docker "
                f"image instead")
            return launch_llama_docker(model_path, alias, args, workdir)
        raise
    server = Server(model_path, alias, args.port, args.ctx_size,
                    args.parallel, args.n_gpu_layers,
                    n_cpu_moe=args.n_cpu_moe, jinja=not args.no_jinja,
                    exe=exe)
    server.start(workdir)
    return Endpoint(server.base_url, alias, args.port, args.parallel,
                    "llama", proc=server.proc, stop=server.stop)
