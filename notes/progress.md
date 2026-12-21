# Progress

The project in parts, done at your own pace. Each subpart takes about 30–60 minutes and ends at a point where it's safe to stop. Do one on a busy day or a whole part on a free one. Tick a box only when its check has passed.

Who does what: **Mine** = you write it. **Run** = you run it on Kaggle and paste the output. Claude does the plumbing, answers questions and reviews your code with `/review-me`.

`/part` with no argument picks up at the first unticked box. `/part 4` starts Part 4, and `/part 4.3` starts that subpart.

## Part 1: Plan and predictions ✅
- [x] 1.1 Read about Orca and PagedAttention
- [x] 1.2 Mine: fill in `notes/plan.md` (goal, hypotheses, baseline fairness, experiments)
- [x] 1.3 PagedAttention quiz (4.5 / 8)

## Part 2: Hugging Face baseline ✅
- [x] 2.1 Learn: what prefill and decode each cost; TTFT vs throughput
- [x] 2.2 Mine: predict the batch 1/8/32 results in `notes/plan.md`, committed before running
- [x] 2.3 Run: `01_baseline`: Setup, Tests, Quick check, then the real baseline
- [x] 2.4 Compare with the predictions and explain the biggest gap (CPU overhead per pass)
- [ ] 2.5 Commit the 8 files in `results/` (the 6 full runs and 2 quick checks)

## Part 3: Block allocator (`src/mini_engine/block_allocator.py`, class `BlockAllocator`)
Pure Python, no tensors, so the tests can run without loading the model.
- [ ] 3.1 Learn: block tables in the PagedAttention paper. How does a sequence's token number map to a physical block and an offset?
- [ ] 3.2 Mine: data structures in `__init__`, then `num_free`, `blocks_needed` and `table`
- [ ] 3.3 Mine: `can_ensure` and `ensure`. A failed `ensure` must change nothing.
- [ ] 3.4 Mine: `free`. A double free must raise an error (see D1.14 in `notes/revision.md`).
- [ ] 3.5 Run: `02_core_dev`, section "Part 3". Done when all 5 tests in `test_block_allocator.py` pass. Then `/review-me`.

## Part 4: Contiguous KV cache (`src/mini_engine/kv_cache.py`)
- [ ] 4.1 Learn: KV cache shapes and size; grouped-query attention (revise D1.11)
- [ ] 4.2 Mine: bookkeeping in `__init__`, then `can_reserve`, `reserve`, `release` and `length`
- [ ] 4.3 Mine: `update` and `advance`
- [ ] 4.4 Mine: `stats`
- [ ] 4.5 Run: `02_core_dev`, section "Part 4". Done when the contiguous cache tests pass **and** `kv_cache` parity passes. Then `/review-me`.

## Part 5: Scheduler (`src/mini_engine/scheduler.py`)
Continuous batching works on the contiguous cache, so this part doesn't need Part 6.
- [ ] 5.1 Learn: iteration-level scheduling in the Orca paper; preemption by recompute
- [ ] 5.2 Mine: `finish`, then `schedule` for the `static` policy, without preemption
- [ ] 5.3 Mine: `schedule` for the `continuous` policy (refill places early)
- [ ] 5.4 Mine: preemption, and `OutOfCacheSpace` for a request that can never fit. The two preemption tests fail until this is done.
- [ ] 5.5 Run: `02_core_dev`, section "Part 5". Done when all scheduler tests pass and `static` and `continuous` parity pass. Then `/review-me`.

## Part 6: Paged KV cache (`src/mini_engine/block_allocator.py`, class `PagedKVCache`)
- [ ] 6.1 Learn: how `update` writes into blocks and gathers them back into one padded tensor
- [ ] 6.2 Mine: bookkeeping in `__init__`, then `can_reserve`, `reserve`, `release` and `length`
- [ ] 6.3 Mine: `update` and `advance`
- [ ] 6.4 Mine: `stats`
- [ ] 6.5 Run: `02_core_dev`, sections "Part 6" and "Everything together". Done when `paged` parity passes and `make test` has nothing skipped and nothing failed. Then `/review-me`.

## Part 7: Experiments (`notebooks/03_experiments.ipynb`)
- [ ] 7.1 Learn: how to benchmark fairly: warm-up, repeats, equal work
- [ ] 7.2 Mine: predict each ablation step in `notes/plan.md`, committed before running
- [ ] 7.3 Run: Quick check and fp16 parity
- [ ] 7.4 Run: the full grid, then commit `results/`. Claude sanity-checks every file.
- [ ] 7.5 Compare each prediction with its result

## Part 8: Analysis (`notebooks/04_analysis.ipynb`)
- [ ] 8.1 Learn: what GPU utilisation does and doesn't tell you
- [ ] 8.2 Run: `04_analysis` and `make plots`
- [ ] 8.3 Mine: explain every plot in your own words; Claude chases odd results
- [ ] 8.4 Re-run anything that turned out wrong

## Part 9: Ship
No new features or experiments.
- [ ] 9.1 Check that `results/` is complete and committed
- [ ] 9.2 Mine: "What I learned" for the README
- [ ] 9.3 README, limitations and resume bullets with `/ship-project`
