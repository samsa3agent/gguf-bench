# gguf-bench

Single-command benchmark of a GGUF model across a full evaluation suite —
reasoning, math, coding, and agentic coding — served **your way**:
weights split across VRAM + DRAM.

## Scorecard

| Category | Benchmark |
|---|---|
| **General reasoning** | GPQA-Diamond, MMLU-Pro, C-Eval, IFBench |
| **Mathematics** | AIME 2026 |
| **Coding** | LiveCodeBench |
| **Agentic coding** | Terminal-Bench 2.1, DeepSWE v1.1 |

## Quickstart (one command)

```bash
python bench_gguf.py
```

That's it. The script will:

1. **Download the model** — default is
   [`samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF)
   (35B-A3B MoE, ~36 GB Q4_K_M single file).
2. **Serve it with Strata** — [Strata](https://github.com/Niko1221/Strata) is a
   GGUF-native MoE inference engine that automatically splits weights across
   **VRAM + DRAM** (hot-expert VRAM pool + RAM overflow), which is exactly how
   a 36 GB MoE model runs on, e.g., an 8 GB GPU + 36 GB RAM box. Resolution order:
   1. an already-running Strata on port 8080 (used as-is)
   2. the `strata` CLI — `strata launch --model-path <model.gguf> --no-tui --yes`
   3. Docker — `ghcr.io/niko1221/strata:<tag>` (GPU image auto-detected;
      override with `--strata-image`)
4. **If Strata refuses the model**, automatically fall back to **llama-server**
   (llama.cpp), which supports the model's `qwen4exp` architecture since
   v1.2.0, using the same VRAM+DRAM split:
   - a `llama-server` on PATH is used; otherwise the **current llama.cpp nightly
     build is downloaded** into `<workdir>/bin` (cached, arch-checked — stale
     builds that don't know `qwen4exp` are skipped);
   - flags mirror Strata's placement: `-ngl 999` (attention/shared weights in
     VRAM) + `--n-cpu-moe 999` (MoE experts in DRAM) + `-ot per_layer_token_embd`
     (the ~14 GB PLE embedding table pinned to DRAM);
   - last resort: Docker `ghcr.io/ggml-org/llama.cpp:server-cuda` (`server`
     without a GPU), override with `--llama-image`.
5. **Run every harness** against that one OpenAI-compatible endpoint:
   - GPQA-Diamond / MMLU-Pro / C-Eval / AIME 2026 → `lm-evaluation-harness`
     via the vendored `gguf_backend.py` (`gguf_local` model, built to match the
     modern `logprobs.content` format of current llama-server/Strata builds)
   - IFBench → `allenai/IFBench` (generate + strict-accuracy eval)
   - LiveCodeBench → `LiveCodeBench/LiveCodeBench` `lcb_runner` (OpenAI-style)
   - Terminal-Bench 2.1 → [Harbor](https://github.com/laude-institute/terminal-bench)
     + mini-swe-agent *(requires Docker)*
   - DeepSWE v1.1 → [pier](https://github.com/datacurve-ai/deep-swe)
     + mini-swe-agent *(requires Docker)*
6. **Print a scorecard** grouped by category and write `<workdir>/results.json`.

## Why Strata may refuse this model (and what the script does about it)

Strata only runs **pinned builds of Qwen4** — its official `.strata` tiers and
the Unsloth UD / ISTA / UkisAI GSQ-RCO GGUF sets (each fingerprinted by tensor
shape/expert count). A **custom single-file re-quantization** — like this
Q4_K_M coding distill (`qwen4exp`, 912 tensors) — is not in that catalog, and
no flag, rename, or re-shard changes that. Strata then exits with:

```
These files cannot be used as they are (this is not a model Strata knows).
Choose the matching model in the list, or check that every shard is in the folder.
```

`bench_gguf.py` **detects that refusal immediately** (it never waits out the
server timeout) and:
- in the default `--server auto` mode: explains why, then **falls back to
  llama-server** with the same VRAM+DRAM split (see Quickstart step 4);
- with `--server strata`: stops with the explanation instead of silently
  switching engines.

To benchmark this exact file *inside Strata*, run plain `strata launch` (no
`--model-path`) and pick a Qwen4-35B-A3B build from its list, then point this
script at it with `--base-url http://127.0.0.1:8080/v1`.

## Requirements

- Python 3.10+
- A GPU for reasonable speed (an NVIDIA GPU enables Strata's CUDA images and
  GPU offload automatically; CPU-only works but is slow)
- Docker — optional, but required for Terminal-Bench and DeepSWE (containerized
  agentic tasks) and for the Strata/llama.cpp Docker fallbacks
- ~40 GB free disk for the default model
- `HF_TOKEN` env var — only needed for gated datasets (GPQA-Diamond);
  accept the terms on the dataset page first

Dependencies (`lm_eval`, `huggingface_hub`, `harbor`, …) are installed on demand
by the script.

## Usage

```bash
# default model, full suite
python bench_gguf.py

# a different HF repo (auto-picks the preferred quant, e.g. Q4_K_M)
python bench_gguf.py --repo some-org/some-model-GGUF

# a local file
python bench_gguf.py --gguf /path/to/model.gguf

# use your own running Strata session instead of launching one
python bench_gguf.py --base-url http://127.0.0.1:8080/v1

# pick subsets / smoke mode
python bench_gguf.py --benchmarks gpqa,ceval --limit 20

# only the agentic ones (needs Docker)
python bench_gguf.py --benchmarks terminal_bench,deepswe
```

### Server flags

| Flag | Default | Meaning |
|---|---|---|
| `--server` | `auto` | `strata` (VRAM+DRAM split; refuses custom files), `llama` (llama.cpp), or `auto` (try Strata, fall back to llama-server on refusal) |
| `--base-url URL` | – | use an already-running OpenAI-compatible server; launch nothing |
| `--strata-port` | `8080` | port of (the) Strata instance |
| `--strata-context` | `32k` | Strata context window |
| `--strata-image` | auto | Strata Docker tag (e.g. `0.2.20-cuda13`) |
| `--llama-server PATH` | auto | llama-server binary (PATH → downloaded nightly; qwen4exp needs ≥ v1.2.0) |
| `--llama-image TAG` | auto | llama.cpp Docker tag (`server-cuda` with GPU, else `server`) |
| `--port` | `8391` | llama-server port (fallback server) |
| `--ctx-size` | `32768` | context size for llama-server |
| `--parallel` | `4` | parallel request slots |
| `--n-gpu-layers` | auto | layers on GPU (auto: all with NVIDIA GPU) |
| `--n-cpu-moe` | auto | experts pinned in DRAM (auto-enabled when model > VRAM) |

### Other flags

- `--limit N` — cap examples per benchmark (smoke mode; **not**
  leaderboard-comparable)
- `--timeout SECS` — per-benchmark timeout (default 24 h)
- `--workers N` — IFBench generation workers
- `--workdir DIR` — where the model, harnesses, logs and results live
  (default `./gguf_bench_work`)
- `--keep-server` — leave the server running after the run (handy to re-run
  benchmarks with different flags without reloading the model)
- `--tb-dataset SPEC` — Harbor dataset for Terminal-Bench
  (default `terminal-bench/terminal-bench@2.1`)
- `--lcb-start/--lcb-end/--lcb-release/--lcb-n/--lcb-evaluate` — LiveCodeBench
  window/size options

## Outputs

- **Printed scorecard** — every benchmark grouped by category, with its metric
  (`acc`, `exact_match`, `pass@1`, `resolved_rate`, `mean_reward`, …)
- **`<workdir>/results.json`** — full per-benchmark results (scores, metrics,
  errors, timing)
- `<workdir>/strata.log` / `server.log` — server logs
- `<workdir>/harnesses/` — cloned benchmark repos

## Notes & caveats

- **Capability probe**: before benchmarking, the script checks which API
  surfaces the endpoint exposes (chat / raw completions / tokenize / forced
  logprobs) and warns about what can't run. MCQ scoring (GPQA, C-Eval) needs
  llama.cpp-style forced logprobs; with a Strata-only server use
  `--benchmarks` subsets or re-run with `--server llama` for full coverage.
- **Gated datasets**: GPQA-Diamond requires `HF_TOKEN` + accepted terms.
- **Agentic benchmarks need Docker** — without it they are reported `skipped`
  with the manual `harbor` / `pier` commands you can run yourself.
- **LiveCodeBench** with `--lcb-evaluate` executes model-generated code in
 -process (LCB's design) — only evaluate in a trusted environment.
- **Memory**: the 35B model needs ~40 GB+ of RAM+VRAM combined. Strata
  manages this split automatically; llama.cpp uses the flags above.
- Use `--limit` smoke runs while developing; they are not comparable to leaderboard scores.