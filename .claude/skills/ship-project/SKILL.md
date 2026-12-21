---
name: ship-project
description: Build README.md from results/, plots/ and notes/log.md, then draft 2-3 resume bullets using only real measured numbers. Use for Part 9 or when the user wants to write up or ship the project.
---

Write up the project from evidence only.

**Check first.** Read every JSON in `results/`, plus `plots/` (with `plots/sources.json`), `notes/log.md`, `notes/plan.md` and `CLAUDE.md`. Stop and report what is missing if:
- there are no throughput results, or no Hugging Face baseline to compare with
- the fp32 parity check is missing or failing for a mode you would report
- results being compared come from different GPUs, dtypes, workloads or request counts
- a record has `git_commit: "unknown"` or `git_dirty: true` (warn, and let the user decide)

Ignore `--quick` runs (1 repeat, 8 or fewer requests for batched modes).

**Then write `README.md`:**
1. Problem
2. Approach, including which parts were written by hand and which Claude wrote
3. Setup: exact GPU, VRAM, library versions, model and dtype, taken from the JSON files
4. Results: table and plots, with the source file for each row
5. Ablations: what each step added, including steps that made things slower
6. Limitations: start from "Known simplifications" in `CLAUDE.md`
7. What I learned: leave exactly `TODO(human): write this section yourself.` Do not draft it
8. How to reproduce: the notebooks and `make` commands

**Number rules.** Every number comes from a file in `results/`. Compute ratios from the unrounded values and never round in the project's favour. If a claim has no file behind it, leave it out. Treat a surprisingly large speedup as a possible bug and raise it before writing it down.

**Resume bullets.** Draft 2–3 in the chat, not in the README. Put the source file after each number, like `(results/<file>.json)`. Name the baseline and hardware. Don't claim to have invented known techniques.

Finish by listing what the user still has to do. Don't commit or push unless asked.
