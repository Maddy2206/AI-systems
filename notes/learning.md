# Concept tracker

Confidence: 1 = heard of it, 3 = can explain it, 5 = could teach it and answer follow-ups. Fill in your honest starting number on Day 1.

| Concept | Confidence (1–5) | Source | Date |
|---|---|---|---|
| Prefill vs decode, and what limits each | 5 | self-rated, Day 1 | 2026-12-19 |
| KV cache: what is stored and why it is valid to reuse | 5 | self-rated, Day 1 | 2026-12-19 |
| KV cache size from a model config | 5 | self-rated, Day 1 | 2026-12-19 |
| Grouped-query attention and its effect on the cache | 4 | self-rated, Day 1 | 2026-12-19 |
| Attention masks for rows with different cached lengths | 1 | self-rated, Day 1 | 2026-12-19 |
| Static vs continuous (iteration-level) batching | 3 | self-rated, Day 1 | 2026-12-19 |
| Internal vs external fragmentation | 5 | self-rated, Day 1 | 2026-12-19 |
| Paged KV memory and block tables | 3 | self-rated, Day 1 | 2026-12-19 |
| Preemption: recompute vs swap | 3 | self-rated, Day 1 | 2026-12-19 |
| TTFT vs throughput trade-offs in scheduling | 3 | self-rated, Day 1 | 2026-12-19 |
| What GPU utilisation does and doesn't measure | 3 | self-rated, Day 1 | 2026-12-19 |
| Why fp16 and padding can change greedy output | 1 | self-rated, Day 1 | 2026-12-19 |

## Quiz history
| Date | Topic | Score | Weak areas |
|---|---|---|---|
| 2026-12-19 | PagedAttention (Day 1) | 4.5 / 8 | The three kinds of KV waste (reserved, internal, external); recompute vs swap, and which one we use; how block size affects waste and the number of running requests |
