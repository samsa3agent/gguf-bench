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

## Serving: llama-server by default (Strata-style VRAM + DRAM split)

Big MoE models don't fit in VRAM. This suite uses the placement Strata
([Niko1221/Strata](https://github.com/Niko1221/Strata)) uses automatically:
**weights split across VRAM and DRAM** — non-expert weights on the GPU, MoE
experts in RAM overflow (e.g. 8 GB VRAM + 36 GB DRAM for this model).

**llama-server is the default engine** (`--server llama`) because it runs
this model: `qwen4exp` is supported since llama.cpp v1.2.0 (Dec 2026). The
same VRAM+DRAM split is mirrored with:

- `-ngl 999` — attention/shared weights on the GPU
- `--n-cpu-moe 999` — MoE experts in DRAM (auto-enabled when the model is
  larger than VRAM; `--n-cpu-moe` to set manually)
- `--override-tensor per_layer_token_embd` — the ~14 GB per-layer token
  embedding (PLE) table of Qwen4-35B-A3B pinned to DRAM, so it never
  fights the experts for VRAM

The llama.cpp binary is resolved as: `llama-server` on PATH → a current
nightly build downloaded into `<workdir>/bin` (stale cached builds that lack
the model's architecture are skipped automatically) → the official Docker
image (`ghcr.io/ggml-org/llama.cpp:server-cuda`, overridable with
`--llama-image`). Force a specific binary with `--llama-server`.

**Strata is opt-in** (`--server strata`): a running instance on
`--strata-port` (default 8080) is used as-is, otherwise the `strata` CLI or
Docker (`ghcr.io/niko1221/strata:<tag>`, NVIDIA tag auto-detected from the
driver; AMD e.g. `0.2.20-rocm-gfx1200` via `--strata-image`) is launched.
If Strata refuses the model file, the run stops with an explanation instead
of hanging.

### Why not Strata by default

Strata only runs **pinned builds** of Qwen4-35B-A3B: the official `.strata`
tiers and the Unsloth UD / ISTA / UkisAI GSQ-RCO GGUF sets. A custom
single-file re-quantization — like the default model here (a Q4_K_M coding
distill, `general.architecture=qwen4exp`, 912 tensors) — is not in its
catalog, and Strata exits with:

> These files cannot be used as they are (this is not a model Strata knows).

No flag, rename, or shard layout changes that. So the default path never
invokes Strata for this model — it goes straight to llama-server with the
same VRAM+DRAM placement, and `python bench_gguf.py` runs end to end with
one command. (If you pass `--server strata` anyway, the refusal is detected
immediately — the harness does not wait out the launch timeout — and the
run stops with this explanation.)

To benchmark this exact file **inside Strata**, run plain `strata launch`
(no `--model-path`), pick a Qwen4-35B-A3B build from its list, then:

```bash
python bench_gguf.py --base-url http://127.0.0.1:8080/v1
```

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
before spending hours); everything chat/generate-based still runs. The
default llama-server has full coverage — drop `--server strata` or
`--base-url` to use it.

## Files

- `bench_gguf.py` — the entry point (download → serve → benchmark → scorecard)
- `bench_server.py` — model download + llama-server management (VRAM+DRAM split)
- `bench_endpoint.py` — endpoint resolution: llama-server (default) / Strata (opt-in)
- `bench_harnesses.py` — the benchmark runners (lm-eval family, IFBench, LiveCodeBench, agentic)
- `bench_util.py` — shared helpers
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

# Strata as the engine (only models in Strata's pinned catalog run):
python bench_gguf.py --server strata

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

- `--server {llama,strata}` (default `llama`), `--base-url URL`, `--api-key ***
- `--strata-port` (8080), `--strata-context` (32k), `--strata-parallel` (4),
  `--strata-image` (Docker tag; NVIDIA auto-detected)
- `--llama-server PATH` (force a llama.cpp binary), `--llama-image TAG`
  (llama.cpp Docker image used when no local binary is available)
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

- **Strata says "These files cannot be used as they are (this is not a model
  Strata knows)"** → the model file is not one of Strata's pinned Qwen4
  builds; expected for custom re-quantizations like the default model. The
  default engine is llama-server, so this only appears when you explicitly
  pass `--server strata` — the script then stops with an explanation instead
  of hanging. Drop `--server strata` (llama-server runs the same model with
  the same VRAM+DRAM split), or load a Strata-catalog build and pass
  `--base-url`.
- **Strata launch fails / never becomes ready** → check `<workdir>/strata.log`.
  Docker path: the image tag must match your GPU (`--strata-image`).
- **"unknown architecture: qwen4exp" from llama-server** → the llama.cpp
  build is older than v1.2.0. Delete `<workdir>/bin` (a current nightly is
  re-downloaded), or point `--llama-server` at a newer build.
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