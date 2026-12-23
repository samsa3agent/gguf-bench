# gguf-bench

Benchmark a GGUF model from Hugging Face across the full scorecard suite.
**Default model: [`samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF)**
(a 35B-A3B MoE, Q4_K_M ≈ 36 GB — too big for VRAM alone).

| Category | Benchmark | Harness used |
|---|---|---|
| General reasoning | GPQA-Diamond | lm-evaluation-harness (`gpqa_diamond_zeroshot`) |
| General reasoning | MMLU-Pro | lm-evaluation-harness (`mmlu_pro`, 14 subjects) |
| General reasoning | C-Eval | lm-evaluation-harness (`ceval-valid`, 52 subjects) |
| General reasoning | IFBench | allenai/IFBench (`generate_responses.py` + `run_eval.py`) |
| Mathematics | AIME 2026 | lm-evaluation-harness + custom task on `MathArena/aime_2026` |
| Coding | LiveCodeBench | LiveCodeBench/LiveCodeBench `lcb_runner` (OpenAI style) |
| Agentic coding | Terminal-Bench 2.1 | harbor + mini-swe-agent (**Docker**) |
| Agentic coding | DeepSWE v1.1 | datacurve `pier` + mini-swe-agent (**Docker**) |

Everything is served through **one** OpenAI-compatible endpoint, and every
harness is pointed at it.

## Serving: the Strata approach (VRAM + DRAM split)

Big MoE models don't fit in VRAM. This suite targets the placement Strata
([Niko1221/Strata](https://github.com/Niko1221/Strata)) uses automatically:
**weights split across VRAM and DRAM** — a hot-expert VRAM pool plus RAM
overflow (e.g. 8 GB VRAM + 36 GB DRAM for this model).

`--server` (default `auto`) resolves in this order:

1. **A Strata already running** on `--strata-port` (default 8080) — used as-is.
2. **The `strata` CLI** — `strata launch --model-path <model dir> --no-tui --yes
   --port 8080 --context 32k --parallel 4 --no-api-key` (Strata splits the
   weights itself; nothing to configure).
3. **Strata via Docker** — `ghcr.io/niko1221/strata:<tag>` with
   `MODEL_PATH=/models` (NVIDIA image tag auto-detected from the driver;
   override with `--strata-image`, AMD e.g. `0.2.20-rocm-gfx1200`).
4. **llama-server fallback** (`--server llama` forces it; `auto` warns then
   falls back). For MoE models larger than VRAM it mirrors the same split:
   `-ngl 999 --n-cpu-moe 999` — non-expert weights on the GPU, MoE experts in
   DRAM (auto-enabled when the model doesn't fit VRAM; `--n-cpu-moe` to set
   manually).

**Already running your own Strata session?** Skip all launching:

```bash
python bench_gguf.py --base-url http://127.0.0.1:8080/v1 [--api-key ***]
```

### Capability probe

Strata is its own engine (it repacks GGUF into a "prepared pack"), so the
script probes the endpoint before benchmarking and tells you exactly what it
can serve:

- `chat` — IFBench, LiveCodeBench, agentic runners
- `completions` — raw `/v1/completions` (lm-eval generate tasks: MMLU-Pro, AIME)
- `tokenize` + `forced_logprobs` — llama.cpp-style `logit_bias` forcing
  (lm-eval MCQ scoring: GPQA, C-Eval)

If forced logprobs are missing, MCQ benchmarks will fail (the script warns
before spending hours); everything chat/generate-based still runs. Re-run
with `--server llama` for full coverage.

## Files

- `bench_gguf.py` — the orchestrator (download → serve → benchmark → scorecard)
- `gguf_backend.py` — vendored lm-eval backend (`--model gguf_local`) that
  understands the **modern** `logprobs.content` format returned by current
  llama-server builds. lm-eval ≤0.4.13's built-in `gguf` backend expects the
  deprecated legacy format (`token_logprobs`/`text_offset`) and silently
  mis-scores against modern llama-server — do not use it here.

## Quick start

```bash
pip install huggingface_hub lm-eval          # core deps (others auto-install)

# the default model, full suite — nothing else to configure:
python bench_gguf.py

# your own Strata session (nothing launched, weights already split):
python bench_gguf.py --base-url http://127.0.0.1:8080/v1

# any other HF GGUF repo / local file:
python bench_gguf.py --repo <repo> [--file model-Q4_K_M.gguf]
python bench_gguf.py --gguf /path/to/model.gguf

# quick smoke run (not leaderboard-comparable):
python bench_gguf.py --benchmarks gpqa,aime2026 --limit 5

# gated datasets (GPQA): accept the terms on the HF dataset page, then:
HF_TOKEN=*** python bench_gguf.py
```

Results: printed scorecard + `<workdir>/results.json`.

## Useful flags

- `--server {auto,strata,llama}`, `--base-url URL`, `--api-key ***
- `--strata-port` (8080), `--strata-context` (32k), `--strata-parallel` (4),
  `--strata-image` (Docker tag; NVIDIA auto-detected)
- `--benchmarks gpqa,mmlu_pro,ceval,aime2026,ifbench,lcb,terminal_bench,deepswe` (or `all`)
- `--limit N` — smoke mode: caps lm-eval docs per task and truncates the
  IFBench prompt file. **Scores are not leaderboard-comparable.**
- `--port`, `--ctx-size` (default 32768), `--parallel`, `--n-gpu-layers`,
  `--n-cpu-moe` (llama-server MoE experts in DRAM)
- `--max-gen-toks` — generation budget for lm-eval generate tasks (AIME);
  keep ≤ `--ctx-size`
- `--lm-timeout` — per-request HTTP timeout (default 3600s)
- `--lcb-n`, `--lcb-start/--lcb-end`, `--lcb-evaluate` (executes generated
  code locally — trusted environments only), `--lcb-debug` (first 15 problems),
  `--lcb-max-tokens`, `--lcb-release`
- `--tb-dataset` — harbor dataset spec (default `terminal-bench/terminal-bench@2.1`)
- `--keep-server` — leave the server up for manual probing afterwards
- `--workdir` — where binaries/models/harness clones/results live.
  **Must be on an executable filesystem** (not a noexec mount like some /tmp).

## How each benchmark is wired (verified against live repos)

**GPQA-Diamond / MMLU-Pro / C-Eval / AIME 2026** — lm-eval with the vendored
`gguf_local` backend. Multiple-choice scoring forces each option token via
`logit_bias` and reads its logprob from the response (verified on llama.cpp
b13368+). AIME 2026 is a custom task (`MathArena/aime_2026`, split `train`,
30 problems) reusing lm-eval's AIME answer-normalization logic; greedy
decoding with long CoT budget. Generate-based lm-eval tasks (MMLU-Pro CoT,
AIME) send raw completion prompts — the convention of lm-eval's gguf
backend, no chat template applied.
*GPQA (`Idavidrein/gpqa`) is a gated dataset — requires HF account + terms
acceptance + `HF_TOKEN`.*

**IFBench** — clones `allenai/IFBench`, generates responses via
`generate_responses.py --api-base <endpoint>/v1 --model <name> [--api-key]`,
then scores with `run_eval.py` (strict accuracy reported).

**LiveCodeBench** — clones the repo and registers the endpoint as an
OpenAIChat-style model at runtime (`lcb_local.py` wrapper adds it to
`lm_styles.LanguageModelStore`), so `OpenAIRunner` talks to the server via
`OPENAI_BASE_URL`. `--evaluate` works without Docker (LCB executes test cases
in-process) — but that runs model-generated code on your machine, so only do
it in a trusted environment.

**Terminal-Bench 2.1** — `harbor run -d terminal-bench/terminal-bench@2.1
-a mini-swe-agent -m openai/<name> --base-url <url>`. Tasks execute in
containers, so **Docker is required**; without it the script prints the exact
manual command. (mini-swe-agent uses LiteLLM, which honors
`OPENAI_BASE_URL`.)

**DeepSWE v1.1** — clones `datacurve-ai/deep-swe`, runs
`pier run -p tasks -a mini-swe-agent -m openai/<name> --base-url <url>`
(pier ≥0.3.1 grades v1.1). Same Docker requirement. Mean reward is parsed
from `jobs/*/verifier/reward.json`.

## Runtime expectations

On a GPU box these are hours-scale runs (MMLU-Pro + C-Eval groups are the
longest; agentic benchmarks are the longest of all). On CPU-only machines
multiply by ~5–20×. Use `--limit` / `--lcb-debug` / `--benchmarks` subsets to
validate plumbing first.

Memory: LiveCodeBench's dataset is script-based and its test-case payloads are
large — generating the split needs roughly 5–8 GB RAM (on a 5 GB-capped
container it gets OOM-killed during dataset generation; that's the harness
limit, not this script). Give LCB a roomy machine, or skip it with
`--benchmarks`. `--lm-timeout` defaults to 3600s/request because generate_until
tasks (MMLU-Pro CoT) can take minutes per question on CPU.

Disk: the default model is ≈36 GB (the script warns if free space < 50 GB).

## Troubleshooting

- **Strata launch fails / never becomes ready** → check `<workdir>/strata.log`;
  the model dir passed to `--model-path` must contain the GGUF. Docker path:
  the image tag must match your GPU (`--strata-image`).
- **MCQ benchmarks (gpqa, ceval) fail against Strata** → the endpoint lacks
  llama.cpp-style forced logprobs (see capability probe above); use
  `--server llama` for those, or skip them.
- **`PermissionError` on llama-server** → workdir on a noexec mount; move it.
- **GPQA fails with "gated"** → accept terms at
  huggingface.co/datasets/Idavidrein/gpqa, export `HF_TOKEN`.
- **Agentic benchmarks skipped** → install/start Docker; the skipped result
  includes the copy-paste command.
- **Server logs**: `<workdir>/server.log` (llama) / `<workdir>/strata.log`
  (Strata CLI). Docker: `docker logs strata-bench`.
