# Revision notes

Every question from quizzes, planning and `/explain`, with my answer, the correct answer and the worked example. Newest at the bottom. Days 1–2 use IDs D1, D2; from Part 3 on, IDs are P<part>.<number>.

**To revise:** read the question, answer it out loud, then open the answer.

Marks: ✅ right, 🟡 partly right, ❌ wrong, ⬜ not answered

<!-- Format for each question:

### P<part>.<number> <short title> <mark>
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

## Day 2 (2026-12-20): what prefill and decode cost

Shared setup: Qwen2.5-0.5B in fp16 on a T4. Processing one token takes about 1 GFLOP (0.5 billion weights × 2 FLOPs), and every forward pass reads about 1 GB of weights. Spec-sheet T4 speeds: 65,000 GFLOP/s and 320 GB/s. KV cache reads and software overhead are ignored, so these are theoretical limits, **not measurements**.

### D2.1 Limits of decode at batch 1 and 8 ⬜
**Q:** a) What is the shortest possible decode step at batch 1, and the most tokens/s? b) What changes at batch 8? c) What eventually stops the scaling? d) Why might real Hugging Face `generate()` be well below (a)?

**My answer:** Don't have any idea of these questions. I have a basic idea about arithmetic intensity, FLOPs, and compute and memory boundedness.

<details><summary>Answer</summary>

- a) 1 GB ÷ 320 GB/s ≈ **3.1 ms**, so at most about **320 tokens/s**.
- b) The weights are read once for 8 tokens, so the step still takes about 3.1 ms: about **2,560 tokens/s**.
- c) Compute becomes the limit at about 65,000 ÷ 320 ≈ **203 FLOPs per byte**, or about 203 tokens per pass. KV cache reads and real compute speed make the gains fade earlier.
- d) Software overhead: Python, and launching many small GPU operations per step.

Where 2 FLOPs per weight comes from: in `y = W x`, each weight is multiplied once and added once.

</details>

### D2.2 Decode at batch 32 🟡
**Q:** 32 requests each process 1 token in the same decode pass. What are the compute and memory times, and is the pass compute-bound or memory-bound?

**My answer:** Total time is 32/65000. Hardware intensity is 65000/320, roughly 203 FLOPs/byte. The tokens' intensity is 32 GFLOP / 320 GB = 0.1 FLOP/byte, less than the hardware, so it is heavily memory-bound.

<details><summary>Answer</summary>

- Compute: 32 ÷ 65,000 s ≈ **0.49 ms**. Correct.
- Memory: 1 GB ÷ 320 GB/s ≈ **3.1 ms**
- Intensity: 32 GFLOP ÷ 1 GB = **32 FLOPs/byte**. 32 < 203, so **memory-bound**.

I divided by 320, which is a speed (GB/s), not the amount of data read (1 GB). Amounts go with amounts, speeds with speeds. Memory takes about 6 times longer than compute, down from about 200 times at batch 1.

</details>

### D2.3 Prefill of a 512-token prompt ✅
**Q:** A 512-token prompt is processed in one forward pass. What is the intensity, and is it compute-bound or memory-bound?

**My answer:** Intensity is 512 / 1 = 512, and it is compute-bound since it is > 203.

<details><summary>Answer</summary>

Correct. Compute: 512 ÷ 65,000 s ≈ **7.9 ms**. Memory: still **3.1 ms**.

</details>

### D2.4 Time for a whole request 🟡
**Q:** One request runs alone with a KV cache: 512 prompt tokens, 100 output tokens. Prefill takes about 7.9 ms and also produces the first output token. Each decode pass takes about 3.1 ms. How many decode passes are needed, and how long do prefill and decode take?

**My answer:** 3.1 ms for processing plus 3.1 ms for generating, so 6.2 ms per token and 620 ms for 100.

<details><summary>Answer</summary>

One pass does both: the latest token goes in and the next token comes out. Prefill gives token 1, so decode needs **99 passes**: 99 × 3.1 ms ≈ **309 ms**, against **7.9 ms** for prefill.

Decode takes about 39 times longer while processing about 5 times fewer tokens.

</details>

### D2.5 TTFT at batch 1 and batch 4 🟡
**Q:** Four identical requests arrive at time 0. Static batching: a new batch starts only when the previous one has finished. When does each request get its first token?

| | Prefill of the batch | Decode of the batch |
|---|---|---|
| Batch size 1 | 10 ms | 300 ms |
| Batch size 4 | 40 ms | 300 ms |

**My answer:** 10 and 40 respectively, since prefill only produces the first token.

<details><summary>Answer</summary>

| Request | 1 | 2 | 3 | 4 | Median |
|---|---|---|---|---|---|
| Batch size 1 | 10 ms | 320 ms | 630 ms | 940 ms | 475 ms |
| Batch size 4 | 40 ms | 40 ms | 40 ms | 40 ms | 40 ms |

I left out the queue. TTFT starts at **arrival**, so at batch 1 request 2 waits 310 ms for request 1 to finish, then needs its own 10 ms prefill.

Batch 1 has the better TTFT only for a request that does not have to wait.

</details>

### D2.6 Passes and useful tokens in a static batch 🟡
**Q:** A static batch of 4 requests wants 20, 40, 60 and 240 output tokens (360 in total, 90 on average). Every pass gives one token to each request still in the batch. a) How many passes are needed, and how many useful tokens come out per pass on average? b) What if all four wanted exactly 90?

**My answer:** a) 240 passes, since it's the highest number, and an average of 360 by 240 per request. b) 90 passes, and the average tokens per pass would be 1.

<details><summary>Answer</summary>

| | Passes | Useful tokens | Useful tokens per pass |
|---|---|---|---|
| a) Mixed | 240 | 360 | 360 / 240 = **1.5** |
| b) Uniform | 90 | 360 | 360 / 90 = **4** |

In (b) I gave tokens per pass for **one request** (1) instead of for the **whole batch** (4).

The average output length gives the useful tokens, but the **longest** output gives the number of passes.

</details>

### D2.7 Median TTFT with a queue ❌
**Q:** 64 identical requests arrive at time 0 and static batching is used, so each batch starts when the previous one has finished. Which has the lower median TTFT, batch 1 or batch 32?

**My answer:** Assuming all requests have the same TTFT, the median at batch 1 would be the TTFT of a single request. For batch 32 it would be more, since there are more requests to process in a batch.

<details><summary>Answer</summary>

**Batch 32**, by a lot. The requests don't have the same TTFT, because most of them queue:

| | Batches in a row | What the median request waits for |
|---|---|---|
| Batch 1 | 64 | about 32 complete requests |
| Batch 32 | 2 | half the requests wait for nothing, half for one batch |

TTFT = **time in the queue** + prefill time. I compared only the prefill times, where batch 1 does win. Same gap as D2.5. **Not measured yet; check against the baseline run.**

</details>

### D2.8 Why is Hugging Face so slow at batch 1? ❌
**Q:** Our limit at batch 1 was about 320 tokens/s (1 GB of weights ÷ 320 GB/s, so 3.1 ms per token). Hugging Face measured 34.9 tokens/s (`uniform`, batch 1), about 28.7 ms per token, with GPU utilisation at 38.5%. Where do the other ~25 ms go, and why does it hurt batch 1 much more than batch 32?

**My answer:** First: maybe because of the hardware architecture and batch size dynamics. After a hint: because the other batches have to wait in batch 1 rather than for batch 32.

<details><summary>Answer</summary>

The **CPU**. Python and `generate()` launch hundreds of small GPU operations per step, one after another, and do bookkeeping between them. While the CPU is working, the GPU often has nothing to run. With a model this small, that overhead is longer than the GPU work itself.

The overhead is about the **same per pass at any batch size**, so a bigger batch shares it among more tokens. From the uniform results (128 passes per batch, prefill included):

| Batch | Passes | Wall time | Time per pass | Tokens per pass |
|---|---|---|---|---|
| 1 | 64 × 128 = 8,192 | 234.66 s | 28.6 ms | 1 |
| 8 | 8 × 128 = 1,024 | 31.47 s | 30.7 ms | 8 |
| 32 | 2 × 128 = 256 | 8.36 s | 32.7 ms | 32 |

A pass at batch 32 takes only about 14% longer than at batch 1, but makes 32 tokens instead of 1. That's why throughput scaled almost 28×.

My answer mixed up two different things: **waiting in the queue** affects TTFT, but throughput depends on **time per pass**, which has nothing to do with the queue.

</details>
