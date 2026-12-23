#!/usr/bin/env python3
"""
bench_gguf.py — benchmark a GGUF model across the full scorecard suite.

Default model: samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF
(35B-A3B MoE, Q4_K_M ~36 GB — too big for VRAM alone; weights split across
VRAM+DRAM). Benchmarks: GPQA-Diamond, MMLU-Pro, C-Eval, IFBench (general
reasoning), AIME 2026 (math), LiveCodeBench (coding), Terminal-Bench 2.1 +
DeepSWE v1.1 (agentic coding).

Serving (--server, default llama): llama-server (llama.cpp, OpenAI-
compatible) with the Strata-style VRAM+DRAM split for big MoE models:
-ngl 999 keeps attention/shared weights in VRAM, --n-cpu-moe 999 moves the
MoE experts to DRAM, and -ot per_layer_token_embd pins the ~14 GB PLE
embedding table (Qwen4-35B-A3B) to DRAM as well. llama-server runs the
default model's qwen4exp architecture, which needs llama.cpp >= v1.2.0 (a
current build is downloaded automatically if none is available). Strata is
opt-in (--server strata) but only serves its pinned Qwen4 catalog builds —
a custom re-quantization like the default model is refused ("These files
cannot be used as they are (this is not a model Strata knows)"), which is
exactly why llama-server is the default. --base-url uses an already-running
server of either kind.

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
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so `import gguf_backend` works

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

from bench_endpoint import probe_capabilities, resolve_endpoint
from bench_harnesses import (  # noqa: F401
    LM_EVAL_TASKS, run_deepswe, run_ifbench, run_lcb,
    run_lm_eval_benchmarks, run_terminal_bench,
)
from bench_server import download_gguf
from bench_util import log  # noqa: F401

def summarize(model_name: str, results: dict, path: Path) -> None:
    lines = ["", "=" * 62, f"RESULTS: {model_name}", "=" * 62]
    if results.get("server"):
        lines.append(f"server: {results['server']} @ {results.get('base_url', '')}"
                     f" (model {results.get('alias', '')})")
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



# --- main ---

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
                    help="llama-server port")
    ap.add_argument("--server", choices=["llama", "strata"],
                    default="llama",
                    help="inference server: 'llama' (default — llama-server "
                         "with the Strata-style VRAM+DRAM split; runs "
                         "qwen4exp models) or 'strata' (Strata; only serves "
                         "models in its pinned catalog — a refusal stops "
                         "the run)")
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
    ap.add_argument("--llama-server", default=None,
                    help="path to a llama-server binary (default: auto — "
                         "PATH, then a downloaded current llama.cpp build; "
                         "qwen4exp models need >= v1.2.0)")
    ap.add_argument("--llama-image", default=None,
                    help="llama.cpp Docker image tag used when no local "
                         "binary is available (default: server-cuda with an "
                         "NVIDIA GPU, else server)")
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
        f"(model {endpoint.alias})")

    # capability probe — warns which harnesses the endpoint can/cannot serve
    caps = probe_capabilities(endpoint.base_url, endpoint.alias)
    results["capabilities"] = caps
    log("endpoint capabilities: "
        + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in caps.items()))
    if not caps["forced_logprobs"]:
        log("WARNING: this endpoint lacks llama.cpp-style forced logprobs — "
            "MCQ benchmarks (gpqa, ceval) will fail. Generative benchmarks "
            "(mmlu_pro, aime2026, ifbench, lcb, agentic) still run. The "
            "default llama-server has full coverage — drop --server strata "
            "or --base-url to use it.")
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
                f"{endpoint.base_url} (model {endpoint.alias})")

    # 4. summary
    out_path = Path(workdir) / "results.json"
    summarize(model_name, results, out_path)


if __name__ == "__main__":
    main()