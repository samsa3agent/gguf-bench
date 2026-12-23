"""Benchmark runners: lm-eval family, IFBench, LiveCodeBench, agentic suites.

Pointed at a single OpenAI-compatible endpoint (see bench_gguf.py).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

from bench_util import _api_key, docker_available, ensure_pkg, log, run_cmd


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


# --- IFBench (allenai/IFBench) ---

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


# --- LiveCodeBench ---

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


# --- agentic: Terminal-Bench 2.1 (harbor) + DeepSWE v1.1 (pier) — need Docker ---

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
                "manual_command": manual,
                "secs": round(time.time() - t0, 1)}