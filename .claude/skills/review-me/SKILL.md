---
name: review-me
description: Review code the user wrote, especially TODO(human) sections, for correctness, edge cases, performance and style. Gives findings and hints without rewriting. Use when the user asks for a review of their own code.
argument-hint: "[file, default: changed CORE files]"
---

Review the user's code: $ARGUMENTS

If no file is given, use `git diff` to find changes in the CORE files: `kv_cache.py`, `block_allocator.py` and `scheduler.py` in `src/mini_engine/`.

1. Read the code, its docstring contract, its tests and its callers (`engine.py`, `cache_api.py`).
2. Check, in this order:
   - **Correctness** against the contract. Trace one small concrete example by hand.
   - **Edge cases**: zero tokens, exact block multiples, full cache, double release, batch order differing from slot order, a request finishing during prefill, preemption followed by re-admission.
   - **Performance**: needless copies, Python loops over tokens, GPU syncs, O(n) bookkeeping.
   - **Style**: naming, dead code, clarity.
3. Report the most serious first. For each finding give `file:line`, what goes wrong with a concrete input, and a **hint**. Also name one or two things done well, if they are real.
4. Do NOT edit the file or show corrected code unless the user asks. If they are stuck, offer a stronger hint first.
5. Separate what you are sure of from what you suspect. Don't run the tests here; name the `02_core_dev.ipynb` section that would confirm it.
6. End with a verdict: ready to test, or fix these first.
