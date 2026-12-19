# Revision notes

Every question from quizzes, planning and `/explain`, with my answer, the correct answer and the worked example. Newest day at the bottom.

**To revise:** read the question, answer it out loud, then open the answer.

Marks: ✅ right, 🟡 partly right, ❌ wrong, ⬜ not answered

<!-- Format for each question:

### D<day>.<number> <short title> <mark>
**Q:** the full question, with any numbers or tables needed to answer it
**My answer:** what I said, uncorrected
<details><summary>Answer</summary>

Correct answer, the worked example, and what I got wrong.

</details>
-->

## Day 1 (2026-12-19): batching, paging and preemption

### D1.1 When does continuous batching not help? 🟡
**Q:** Compared with static batching, when does continuous batching not help, and why?

**My answer:** When there is a single request only.

<details><summary>Answer</summary>

Right, but that is one case of a wider rule: it doesn't help when static batching leaves **no empty places**. That includes uniform output lengths, even at batch 32 with a full queue, because everyone in a batch finishes together.

Continuous batching doesn't make any step faster. It only fills empty places.

</details>

### D1.2 Count the steps: static vs continuous 🟡
**Q:** There are 2 batch places and 4 requests, A to D, in that order. Count decode steps only. How many steps do static and continuous take?

| | A | B | C | D |
|---|---|---|---|---|
| Uniform | 4 tokens | 4 | 4 | 4 |
| Mixed | 8 tokens | 2 | 2 | 2 |

**My answer:** Mixed continuous: 6 steps in place 2. Uniform: 10 steps.

<details><summary>Answer</summary>

| | Static | Continuous |
|---|---|---|
| Uniform | 8 | 8 |
| Mixed | 10 | 8 |

Mixed, static: B is done at step 2, but C and D must wait for A. A dot is a wasted place.
```
step      1  2  3  4  5  6  7  8 | 9  10
place 1   A  A  A  A  A  A  A  A | C  C
place 2   B  B  .  .  .  .  .  . | D  D
```
Mixed, continuous:
```
step      1  2  3  4  5  6  7  8
place 1   A  A  A  A  A  A  A  A
place 2   B  B  C  C  D  D  .  .
```
Uniform, static (no dots, so there is nothing to improve):
```
step      1  2  3  4 | 5  6  7  8
place 1   A  A  A  A | C  C  C  C
place 2   B  B  B  B | D  D  D  D
```
Place 2 is busy for 6 steps, but the run ends when the **last** place finishes, so the total is 8.

</details>

### D1.3 Uniform lengths: is static faster? 🟡
**Q:** All requests have the same output length. Is static faster, continuous faster, or are they about the same?

**My answer:** Static is faster, since batch sizes are equal and get scheduled evenly. With continuous, a longer request might be scheduled first and starve the others.

<details><summary>Answer</summary>

Claude's prediction is **about the same**: "no empty places" means static wastes nothing, not that it is faster. **Not measured yet; check on Day 5.**

The starvation argument doesn't apply here, because with uniform lengths no request is longer. With mixed lengths it is static batching that makes short requests wait for the long one.

</details>

### D1.4 Work done with and without a KV cache 🟡
**Q:** The prompt is 100 tokens and you generate 100 more. Roughly how many tokens does the model process without a cache, and with one?

**My answer:** Without: 100 + 101 + ... + 199, around 15k. With: only 100, since the prompt is cached. A big gain.

<details><summary>Answer</summary>

- Without a cache: 100 + 101 + ... + 199 = **14,950**. Correct.
- With a cache: about **200**. The prompt is processed once, then each generated token is processed once, when it is fed back in.

The gain grows with output length, because the no-cache total grows roughly with the square of the length. But 75 times fewer tokens does not mean 75 times faster: a GPU processes a whole sequence in one parallel pass.

</details>

### D1.5 Wasted space: contiguous vs paged ✅
**Q:** A request has 100 cached tokens. How many reserved positions are unused with a contiguous slot of 768 tokens? With blocks of 16 tokens?

**My answer:** Contiguous wastes 668. Paged needs 7 blocks, so it wastes 12.

<details><summary>Answer</summary>

- Contiguous: 768 − 100 = **668**
- Paged: 100 / 16 rounds up to 7 blocks; 7 × 16 − 100 = **12**

</details>

### D1.6 Same memory, same batch size: which is faster? ✅
**Q:** Contiguous and paged caches both fit all 8 requests. The paged cache must copy its blocks back into one tensor on every layer, at every step. Which has the higher throughput?

**My answer:** Paged has less, because both produce the same tokens but paged has to gather for each request, so it takes more time in memory movement.

<details><summary>Answer</summary>

Correct. Both make 8 tokens per step, and throughput = tokens per step ÷ time per step.

**Restaurant picture:** contiguous gives each of the 8 guests one 768-seat table. Paged gives each guest a few 16-seat tables around the room, and the waiter must collect from all of them before every course. If all 8 guests fit either way, the saved space buys nothing.

Saved memory becomes speed only if you use it, for example to run more requests.

</details>

### D1.7 Half the memory: which is faster? 🟡
**Q:** Now there is memory for only 4 slots of 768 tokens, still with batch size 8. Which cache has the higher throughput, and why?

**My answer:** Paged, since it can preempt any request and start a new one, whereas in contiguous a longer request can starve others.

<details><summary>Answer</summary>

Paged is the sound prediction, but for a different reason: it can run **up to 8 requests at once instead of 4**. Preemption is a **cost**, not the source of the gain. Paged wins only if the extra requests outweigh the gathering and recomputing. **Not measured yet; check on Day 5.**

The numbers: 4 × 768 = 3,072 positions = 192 blocks of 16. Shared by 8 requests, that is 24 blocks or 384 tokens each. A finished request in our mixed workload averages about 400 tokens, so 8 often fit, but not always.

</details>

### D1.8 Which request should be preempted? 🟡
**Q:** Blocks have run out. The victim loses its whole cache and must recompute it later.

| | Arrived | Tokens cached | Still to generate |
|---|---|---|---|
| A (oldest) | first | 400 | 10 |
| B (newest) | last | 50 | 200 |

a) How many tokens are recomputed for each? b) Which frees its blocks soonest if left running? c) What is one advantage of preempting A? d) Which would you choose?

**My answer:** a) 400 and 50. b) B, since it has fewer tokens cached. c) B has fewer tokens, so it finishes faster. d) Oldest, since we don't need the "still to generate" column.

<details><summary>Answer</summary>

- a) Correct: **400 and 50**.
- b) **A.** What counts is tokens still to generate: 10 steps against 200.
- c) It frees more space: 400 / 16 = **25 blocks**, against 4 for B.
- d) A judgement call. Oldest frees more blocks; newest throws away less work and keeps first come, first served. I chose the oldest, Claude expects the newest. **Test both on Day 5.**

A real scheduler doesn't know how many tokens are still to come. Also, "evict the oldest page" from operating systems doesn't carry over: every running request uses its whole cache on every step, so nothing is idle.

</details>

### D1.9 Is the Hugging Face baseline fair? 🟡
**Q:** Who does each difference favour? (1) HF prefills a batch of prompts at once, ours one at a time. (2) HF waits for the longest request, ours refills places early.

**My answer:** (1) Don't know. (2) Ours.

<details><summary>Answer</summary>

1. **HF.** One pass over 8 prompts costs much less than 8 separate passes.
2. **Ours.** Correct, and it is the effect we want to measure.
3. Also: `generate()` does more general-purpose work per step, which favours ours.

So the cleanest evidence is our `static` mode vs our `continuous` mode, where only the admission rule differs.

</details>

### D1.10 Quiz 1: the three kinds of KV cache waste 🟡 (1 / 2)
**Q:** Name the three ways that existing systems waste KV cache memory. Which one does paging still leave a little of, and why at most one block per request?

**My answer:** Fragmentation, where there is no continuous space to allocate. KV cache size is 2 × hidden × bytes × layers, so it grows with model complexity.

<details><summary>Answer</summary>

1. **Reserved:** held for tokens this request will produce later.
2. **Internal fragmentation:** set aside for the maximum length but never used.
3. **External fragmentation:** gaps between allocations that are too small to use. (The one I described.)

Paging removes the third, because any free block will do. A little of the second remains: a block is added only when the last one is full, so only the **last block** can be partly empty.

The size formula says how big the cache is, not how it is wasted.

</details>

### D1.11 Quiz 2: KV cache size 🟡 (1.5 / 2)
**Q:** Qwen2.5-0.5B has 24 layers, 14 attention heads, 2 KV heads, head size 64, and fp16 (2 bytes). a) Bytes per token? b) MB for a 768-token slot? c) How many times bigger without grouped-query attention?

**My answer:** a) 2 × 24 × 2 × 64 × 2. b) Multiply a) by 768. c) 12 times (a slip: I divided the layers by 2 instead of the heads).

<details><summary>Answer</summary>

- a) 2 (K and V) × 24 layers × 2 KV heads × 64 × 2 bytes = **12,288 bytes** per token
- b) 12,288 × 768 = 9,437,184 bytes, about **9.4 MB**
- c) 14 / 2 = **7 times**. Layers are the same in both cases, so they cancel out.

At batch 32 that is 32 × 9.4, about 302 MB: small next to a T4's 16 GB, so the half-memory experiment needs an artificial limit.

</details>

### D1.12 Quiz 3: bringing back a preempted request 🟡 (1 / 2)
**Q:** a) What are the two ways to get a preempted request's KV cache back? b) What does each cost? c) Which one does our engine use?

**My answer:** a) Recompute it, or store it in memory and access it later. b) Recompute costs extra time. Storing costs memory and would block other requests. c) Paged KV caching.

<details><summary>Answer</summary>

- a) **Recompute** and **swap**. Correct.
- b) Recompute costs GPU compute. Swap moves the cache to **CPU memory**, so it doesn't block other requests; its cost is **copying** over the CPU–GPU connection, out and back.
- c) **Recompute.** Paged caching is how we store the cache, not how we recover it. The request returns to the queue, and a new prefill runs over its prompt plus everything generated so far.

Recompute is cheaper than it sounds: all those tokens are known now, so one parallel pass rebuilds the cache.

</details>

### D1.13 Quiz 4: changing the block size 🟡 (1 / 2)
**Q:** Blocks change from 16 tokens to 512, with the same total memory. a) How much does a request with 100 tokens waste? b) What happens to the number of requests that can run at once? c) Why not use blocks of 1 token?

**My answer:** a) 88 instead of 12, but nothing is wasted when the length divides evenly. b) It increases, since blocks hold more tokens. c) It would take a lot of time in memory swapping.

<details><summary>Answer</summary>

- a) 512 − 100 = **412**. An exact fit does waste nothing, but lengths vary, so on average about **half a block** is wasted per request: around 8 tokens with size 16, around 256 with size 512.
- b) It **decreases**. With the same memory, bigger blocks mean fewer of them: 3,072 positions is 192 blocks of 16, but only **6 blocks of 512**, so at most 6 requests.
- c) The cost is **gathering** and bookkeeping: 100 tokens would be 100 separate blocks. (Swapping means moving to CPU memory.)

Contiguous caching is what paging turns into when blocks get huge.

</details>

### D1.14 What would break if a block were freed twice? ⬜
**Q:** When request A finishes, a bug adds its block 7 to the free list twice. B and C then both need a block. a) What happens? b) Does it crash, and what would a user notice? c) Which check would catch it?

**My answer:** Not answered (this question was replaced during the quiz).

<details><summary>Answer</summary>

- a) B and C can both be given block 7, and they overwrite each other's keys and values.
- b) No crash. At least one of them attends to the other's data, so its text quietly goes wrong.
- c) `test_random_operations_never_share_or_leak_blocks` checks that no block has two owners. The comparison with Hugging Face could also catch it, but only if two requests happened to share a block during that run.

Silent corruption is worse than a crash, which is why a double free must raise an error.

</details>
