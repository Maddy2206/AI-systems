# Project plan

Written on Day 1.

## Goal
By the end of the week we will have built a mini inference engine with paged KV caching and scheduling algorithms, running Qwen2.5-0.5B.

**Question:** Compared with HF `generate()` across various batch sizes, how much does continuous batching change throughput and TTFT, and when does it not help?

## Hypothesis
Written on Day 1, before measuring anything.
- KV cache vs no cache: a big gain. Without a cache, 100 prompt + 100 output tokens means processing 100 + 101 + ... + 199, around 15k tokens, because keys and values are computed again for every token. (With a cache: about 200.)
- Static vs continuous batching, uniform lengths: static is faster, since batch sizes are equal and the batches get scheduled evenly. (Claude's counter-prediction: about the same, because there are no empty places to fill. Check on Day 5.)
- Static vs continuous batching, mixed lengths: continuous performs well, since it adapts to the various sizes of the requests.
- Contiguous vs paged cache, same memory: paged has less throughput, because both produce the same tokens but paged has to gather the blocks for each request, so it takes more time in memory movement.
- Contiguous vs paged cache, half the memory: paged has more throughput. (Reason corrected in discussion: it can run up to 8 requests at once instead of 4. Preemption is a cost, not the source of the gain.)

### Day 2 predictions: Hugging Face baseline
Written on Day 2, before running it.
- Throughput, uniform, relative to batch 1: approximately 8x at batch 8 and 32x at batch 32. (No reason given; it is what you get if every pass takes the same time at any batch size. Claude's counter-prediction: both fall short, batch 32 by more, because prefill is compute-bound and KV cache reads grow with the batch.)
- Throughput, mixed: the gain from batch 1 to batch 32 is smaller than on uniform, since useful tokens per pass decreases. (Claude expects the same.)
- Median TTFT, uniform: lower at batch 1, since batch 32 has more requests to process in a batch. (This assumed every request has the same TTFT and left out the queue. Corrected in discussion: lower at batch 32, because at batch 1 the median request waits for about 32 earlier requests to finish.)

## Baseline
Hugging Face `generate()`, static left-padded batches, greedy, fp16, same requests and GPU.

Where it is not equal (worked out with Claude):
- HF prefills a whole batch of prompts at once, ours one at a time. Favours HF.
- HF waits for the longest request in a batch, ours refills places early. Favours ours, and it is the effect we want to measure.
- `generate()` does more general-purpose work per step than our small loop. Favours ours.

So the cleanest evidence for continuous batching is our `static` mode vs our `continuous` mode, where only the admission rule differs.

## Metrics and how each is measured
| Metric | How it is measured |
|---|---|
| Throughput | Requested output tokens / wall time, median of 3 runs after a warm-up |
| TTFT p50, p99 | First token time minus arrival time; all requests arrive at t=0 |
| Latency p50, p99 | Finish time minus arrival time (with 64 requests, p99 is close to the maximum) |
| GPU utilisation | `nvidia-smi` sampled every 0.5 s |
| KV fragmentation | 1 − used / reserved token positions, averaged over steps |
| Peak memory | `torch.cuda.max_memory_allocated` |
| Correctness | Greedy tokens identical to Hugging Face in fp32 |

## Experiments to run
- [ ] Baseline at batch 1/8/32, uniform and mixed workloads
- [ ] Ablation: no_cache, kv_cache, static, continuous, paged
- [ ] Paged cache with half the memory (does it preempt? what does that cost?)
- [x] Contiguous cache with half the memory, meaning half the slots (batch 4 and 16). Missing from `bench/run_all.py`; added to `bench/run_all.py` in Part 2
- [ ] fp16 parity rate
- [ ] Preemption victim: oldest vs newest, with half the memory. My choice is the oldest (frees more blocks); Claude expects the newest (throws away less work)
- [ ] Optional: block size 8/16/64 vs fragmentation and speed

## Out of scope
See `CLAUDE.md`. New ideas go here instead of being built:
- (none yet)

## Key reading
- [ ] Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu (verify link)
- [ ] Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023. https://arxiv.org/abs/2309.06180 (verify link)
- [ ] kipply, "Transformer Inference Arithmetic". https://kipp.ly/transformer-inference-arithmetic/ (verify link)
- [ ] Hugging Face Transformers docs, KV cache guide. https://huggingface.co/docs/transformers/kv_cache (verify link)
