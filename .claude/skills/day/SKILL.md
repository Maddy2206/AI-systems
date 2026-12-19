---
name: day
description: Give the plan for one day (1-7) of the project week, with a learning task first, then build tasks split into mine and yours, and a definition of done. Use when the user starts a day or asks what to do today.
argument-hint: "[1-7]"
---

Plan day $ARGUMENTS of the project week.

If that is not a number from 1 to 7, work out the likely day from `notes/log.md` and confirm it with the user.

1. Read `CLAUDE.md`, `notes/plan.md` and `notes/log.md`. If an earlier day is unfinished, say so first and adjust today's plan.
2. Give today's plan in this shape, and keep it short:
   - **Learn first (30–45 min):** one specific paper section, doc page or concept, and what to look for in it.
   - **Mine:** the CORE tasks for the user, in order, with file names.
   - **Yours:** the plumbing tasks for Claude.
   - **Run:** which notebook, and which sections of it.
   - **Done when:** 2–4 checks that can be verified.
3. Wait for the user to finish the learning task, then start on "yours". Never do a "mine" task.

| Day | Learn | Mine | Yours | Run |
|---|---|---|---|---|
| 1 | Orca: iteration-level scheduling. PagedAttention: the memory problem and the design | Fill in `notes/plan.md` | Guide and quiz, no code | none |
| 2 | What prefill and decode each cost; TTFT vs throughput | Predict the batch 1/8/32 results in writing, before running | Fix any harness problems | `01_baseline` |
| 3 | KV cache shapes and size; grouped-query attention | `BlockAllocator`, then `ContiguousKVCache` | Answer questions, `/review-me` | `02_core_dev`, Day 3 |
| 4 | Continuous batching and preemption | `Scheduler`, then `PagedKVCache` | Answer questions, `/review-me` | `02_core_dev`, Day 4 |
| 5 | How to benchmark fairly: warm-up, repeats, equal work | Predict each ablation step, then compare | Run support, sanity-check the results | `03_experiments` |
| 6 | What GPU utilisation does and doesn't tell you | Explain every plot in your own words | Analysis help, fixes | `04_analysis` |
| 7 | none | "What I learned" in the README | README and bullets | none |

**Day 1: write no code.** Go through `notes/plan.md` one section at a time. Ask what the user thinks, push back on vague answers, and write down their wording. Then ask 3–5 questions on the PagedAttention paper, one at a time, with grading.

**Every day:** save each question you ask to test the user's understanding to `notes/revision.md`, using the format at the top of that file: the full question, the user's answer uncorrected, then the correct answer with its worked example inside `<details>`. Do this once the topic is finished, not while the question is still open.

**Day 7: shipping mode.** No new features or experiments. Check that `results/` is complete and committed, then follow the `ship-project` skill.
