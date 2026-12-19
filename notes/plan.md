# Project plan

Fill this in on Day 1 with `/day 1`. Replace the prompts in italics with your own words.

## Goal
_In two sentences: what will exist at the end of the week, and what question will it answer?_

## Hypothesis
_Which step of the ablation will help most, on which workload, and why? Write it before measuring._
- KV cache vs no cache:
- Static vs continuous batching, uniform lengths:
- Static vs continuous batching, mixed lengths:
- Contiguous vs paged cache, same memory:
- Contiguous vs paged cache, half the memory:

## Baseline
Hugging Face `generate()`, static left-padded batches, greedy, fp16, same requests and GPU.

_Why is this a fair baseline? Where is it unfair, and to which side?_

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
- [ ] fp16 parity rate
- [ ] _Optional: block size 8/16/64 vs fragmentation and speed_

## Out of scope
See `CLAUDE.md`. _Add anything you are tempted by here, instead of building it._

## Key reading
- [ ] Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu (verify link)
- [ ] Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023. https://arxiv.org/abs/2309.06180 (verify link)
- [ ] kipply, "Transformer Inference Arithmetic". https://kipp.ly/transformer-inference-arithmetic/ (verify link)
- [ ] Hugging Face Transformers docs, KV cache guide. https://huggingface.co/docs/transformers/kv_cache (verify link)
