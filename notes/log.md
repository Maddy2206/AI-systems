# Work log

One entry per session, newest at the bottom. `/log` writes these.

<!-- Template:

## YYYY-MM-DD, Part N.x to N.y
**Built:** (who wrote it: me or Claude)
**Why:**
**What broke:**
**What I learned:**
**Open questions:**
**Review next:**

-->

## 2026-12-19, Day 1
**Built:**
- Project scaffold: engine plumbing, benchmarks, tests, notebooks, skills (Claude). Only syntax-checked; nothing has been run yet.
- `notes/plan.md`: goal, five hypotheses, baseline fairness, experiments (me, with corrections from Claude marked in the text).
- Starting confidence scores in `notes/learning.md` (me).

**Why:** To fix the question and the predictions before measuring. The question is how much continuous batching changes throughput and TTFT compared with HF `generate()`, and when it does not help.

**What broke:**
- The benchmark grid had no contiguous cache at half memory, so the half-memory comparison with paged would have been unfair. Not fixed yet; Claude adds it on Day 2.
- Claude Code's prompt suggestions showed quiz answers. Turned off for this project in `.claude/settings.local.json`; not confirmed to have taken effect.

**What I learned:** On day 1 I learnt what is the need to page the KV cache, and the three reasons why we need better memory management. Also learnt what will happen if we increase or decrease block size, eviction etc., and how static vs continuous batching works.

PagedAttention quiz: 4.5 / 8. Weak areas are in `notes/learning.md`.

**Open questions:**
- Uniform lengths: is static faster than continuous (my prediction) or about the same (Claude's)?
- Preemption victim: oldest (my choice) or newest (Claude's)?
- Does paging at half memory gain more from running extra requests than it loses to gathering and recomputing?

**Review tomorrow:** What prefill and decode each cost. In the KV cache hypothesis I counted only the 100 prompt tokens and left out the generated ones, and Day 2's TTFT and throughput numbers depend on this difference.
