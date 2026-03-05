# Chunked Prefill Benchmark Results

## Setup
- Model: Qwen3-0.6B
- Prompts: 8 short prompts (~25 tokens each)
- max_tokens: 128
- `enforce_eager=True` — CUDA graphs disabled (conservative baseline)

> With CUDA graphs enabled, pure decode throughput would be higher for all configs. However, mixed batches (chunked prefill + decode) always run in eager mode regardless, since dynamic shapes prevent graph capture. The TTFT and prefill improvements shown here are unaffected by this.

## Results

| Config | Total (s) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Peak Mem |
|---|---|---|---|---|---|
| legacy (size=0) | 8.52 | 2.36 | 113 | 154 | 3.99 GB |
| chunked_prefill_size=1 | 9.64 | 1.91 | 116 | 131 | 3.97 GB |
| chunked_prefill_size=64 | **6.62** | **0.13** | 2627 | 155 | 3.98 GB |
| chunked_prefill_size=512 | 6.78 | 0.15 | 2368 | 152 | 3.98 GB |

## Observations

### 1. TTFT (Time to First Token) — biggest win
- `size=64` and `size=512` achieve **~0.13–0.15s TTFT** vs **2.36s** for legacy
- That's an **~18x improvement** in first-token latency
- Reason: chunked prefill batches multiple sequences into fewer forward passes,
  so the first decode token is produced much earlier

### 2. Prefill throughput
- `size=64` hits **2627 tok/s** prefill vs **113 tok/s** legacy
- The large gap is because the legacy path processes prefill one batch at a time
  without interleaving decode, while chunked prefill batches seqs together
- `size=1` matches legacy prefill throughput (~116 vs 113) because it still
  processes one token per step — no batching benefit

### 3. Decode throughput
- Legacy and `size=64/512` are comparable (~152–155 tok/s)
- `size=1` is noticeably slower (**131 tok/s**) because 1-token chunks prevent
  efficient batching and add per-step scheduler overhead
- Practical recommendation: avoid `size=1` in production; use `size=64` or larger

### 4. Peak GPU memory
- All modes land at **~3.97–3.99 GB** — essentially flat
- With short prompts (~25 tokens), chunked prefill doesn't demonstrate memory
  savings; the benefit would appear with long prompts (thousands of tokens)
  where monolithic prefill causes large KV cache spikes

### 5. Total time
- `size=64` is the fastest overall at **6.62s** — better TTFT and comparable decode
- Legacy is slower total (8.52s) because decode can't start until all prefill is done
- `size=1` is the slowest (9.64s) due to decode overhead

## Recommendation

Use `chunked_prefill_size=64` as a sensible default for short-to-medium prompts.
For long prompts (>512 tokens), larger chunk sizes reduce the number of prefill
steps but may increase peak memory. Tune based on workload.
