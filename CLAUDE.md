# Mini inference engine from scratch

## Project
**Goal.** Build a small LLM inference engine for Qwen2.5-0.5B that has its own KV cache, paged KV allocator and continuous-batching scheduler, then measure what each part contributes. The point is to understand why modern serving engines work the way they do, by building the key parts by hand.

**Angle.** The techniques are known (Orca, vLLM) and this project does not claim to have invented them. What it adds is a clean ablation on one GPU: no cache → KV cache → static batching → continuous batching → paged KV, on uniform and mixed-length traffic, with fragmentation measured and every step checked token by token against Hugging Face.

**Key metrics.** Throughput (output tokens/s) at batch 1/8/32, GPU utilisation, KV fragmentation. Supporting: TTFT, p50/p99 latency, peak memory.

**Baseline to beat.** Hugging Face `generate()` with static left-padded batches, same model, dtype, requests and GPU (`bench/bench_hf.py`).

## Who writes what
**CORE, written by me (the human):**
- `src/mini_engine/kv_cache.py`: contiguous KV cache
- `src/mini_engine/block_allocator.py`: block allocator and paged KV cache
- `src/mini_engine/scheduler.py`: static and continuous batching, preemption

**PLUMBING, written by Claude:** everything else (model, loading, engine loop, benchmarks, plots, tests, notebooks).

## Learning rules
- I'm learning. Before writing non-trivial code, explain the approach in 3–5 lines.
- The CORE items above are mine. Scaffold around them and leave a `TODO(human)` marker with clear instructions, inputs/outputs and hints. Never write the implementation unless I explicitly say "write the core for me".
- Never invent, estimate or round up benchmark numbers. Every number in a README, plot or chat message must come from a file in `results/`.
- Every experiment writes a JSON log to `results/` through `bench/log_result.py`, with: timestamp, git commit, hardware (GPU name, VRAM), model, dtype, batch size, sequence lengths, engine/version, and the metrics.
- If a result looks surprisingly good, look for a bug before reporting it.
- No speed number counts until the fp32 parity check passes for that mode.
- At the end of each work session (`/log`), append to `notes/log.md`: what was built, why, what broke, what I learned, and open questions.
- Save every question that tests my understanding to `notes/revision.md`, with my answer, the correct answer and the worked example, so I can revise from it. This applies in normal chat too, not only in skills. Never put the solution to an unfinished `TODO(human)` there.
- Develop with the tiny model (Qwen2.5-0.5B). Final benchmarks run on GPU.

## Where code runs
- There is no GPU on this machine. **Don't pip-install, run tests or run benchmarks here.** Checks that need only the standard library (such as `ast.parse`) are fine.
- I run the notebooks in `notebooks/` on **Kaggle** (preferred, GPU T4 x2, first GPU only) or Colab. Keep them thin: logic belongs in `src/` and `bench/`.
- Flow: edit here → commit → I push → re-run the notebook's setup cell → download `outputs.zip` → unzip it here → commit `results/`.
- When something needs running, tell me which notebook and cell, and ask me to paste the output. Never describe code as working until I have.

## Parts, not days
The work is split into parts and subparts in `notes/progress.md`, done at my own pace: one subpart on a busy day, several on a free one. `/part` picks up at the first unticked box. Tick a box only when its check has passed.

| Part | Focus | Done when |
|---|---|---|
| 1 | Plan and predictions | `notes/plan.md` filled in |
| 2 | Hugging Face baseline | `01_baseline` results logged and committed |
| 3 | Block allocator (mine) | Allocator tests pass |
| 4 | Contiguous KV cache (mine) | `kv_cache` mode passes parity |
| 5 | Scheduler (mine) | `static` and `continuous` pass parity |
| 6 | Paged KV cache (mine) | Every test passes with none skipped |
| 7 | Experiments | Full grid from `03_experiments` committed |
| 8 | Analysis and fixes | Every plot explained, odd results chased |
| 9 | Ship | README, limitations, resume bullets with `/ship-project` |

Continuous batching works on the contiguous cache, so Part 5 doesn't need Part 6.

## Out of scope
Custom CUDA/attention kernels, multi-GPU, quantization, speculative decoding, prefix sharing, chunked prefill, HTTP serving, sampling other than greedy, any second model architecture.

## Known simplifications (keep them in the README)
- Prompts are prefilled one at a time, while the Hugging Face baseline prefills a whole batch.
- The paged cache gathers blocks into a padded tensor on every layer, which costs time that a custom kernel would avoid.
- All requests arrive at time zero, so TTFT includes queueing.

## Commands
Run on Kaggle/Colab, from the repo root:
- `make setup`: install dependencies
- `make test`: run the tests; unfinished CORE items are skipped (`ARGS="tests/test_scheduler.py"` for one file)
- `make bench`: parity check, then the full grid (`ARGS="--quick"` for a small run)
- `make plots`: build `plots/` from `results/`
