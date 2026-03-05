# Add Chunked Prefill Support

## What is Chunked Prefill?

In the original implementation, prefill (processing the prompt) blocks decode (generating tokens) entirely — all prompts must be fully processed before any sequence produces its first token. This causes high time-to-first-token (TTFT) latency, especially under batched workloads.

Chunked prefill breaks the prompt into fixed-size chunks and interleaves prefill steps with decode steps. This means decoding sequences keep running while new prompts are being ingested, reducing TTFT significantly.

## Changes

### New feature: `chunked_prefill_size` config parameter
- Default: `512` (enabled by default)
- Set to `0` to restore legacy behavior
- Controls how many prompt tokens are processed per step per sequence

### Files changed

**`nanovllm/config.py`**
- Added `chunked_prefill_size: int = 512`

**`nanovllm/engine/sequence.py`**
- Added `num_computed_tokens` field to track per-sequence progress through chunked prefill
- Added `is_prefill` property: `num_computed_tokens < num_prompt_tokens`
- Updated `__getstate__`/`__setstate__` for tensor-parallel shared memory serialization

**`nanovllm/engine/scheduler.py`**
- Added `schedule_chunked()`: two-pass scheduler that processes running sequences once per step, then admits new sequences from waiting
- Renamed original `schedule()` to `schedule_legacy()` (used when `chunked_prefill_size=0`)
- Changed `schedule()` return type from `(list[Sequence], bool)` to `(list[Sequence], list[int])` (chunk sizes per sequence)
- Updated `postprocess()` to accept `chunk_sizes` and advance `num_computed_tokens` correctly
- Fixed `preempt()` to reset `num_computed_tokens = 0`

**`nanovllm/engine/model_runner.py`**
- Added `prepare_inputs()`: unified varlen path for mixed batches (chunked prefill + decode in the same forward pass)
- Updated `run()` to dispatch to `prepare_decode` (pure decode) or `prepare_inputs` (prefill/mixed)
- Fixed `warmup_model()` to use `prepare_prefill` directly (warmup sequences have no block tables)

**`nanovllm/engine/llm_engine.py`**
- Updated `step()` to work with `chunk_sizes` list instead of `is_prefill` bool

## Benchmark

Hardware: RTX 4070 Laptop (8GB) | Model: Qwen3-0.6B | 8 prompts | max_tokens=128 | `enforce_eager=True` (no CUDA graphs)

> All runs use eager mode only — CUDA graph optimizations are disabled. This is a conservative baseline: with CUDA graphs enabled, pure decode throughput would be higher for all configs, but the TTFT and prefill gains from chunked prefill would remain the same.

| Config | Total (s) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Peak Mem |
|---|---|---|---|---|---|
| legacy (size=0) | 8.52 | 2.36 | 113 | 154 | 3.99 GB |
| chunked_prefill_size=1 | 9.64 | 1.91 | 116 | 131 | 3.97 GB |
| chunked_prefill_size=64 | **6.62** | **0.13** | 2627 | 155 | 3.98 GB |
| chunked_prefill_size=512 | 6.78 | 0.15 | 2368 | 152 | 3.98 GB |

Key results:
- **~18x lower TTFT** with `size=64` vs legacy (0.13s vs 2.36s)
- **Comparable decode throughput** to legacy at `size=64` (155 vs 154 tok/s)
- **Flat memory usage** across all modes for short prompts; benefit increases with long prompts

## Usage

```python
# Default (chunked, size=512)
llm = LLM("/path/to/model")

# Tune chunk size
llm = LLM("/path/to/model", chunked_prefill_size=64)

# Disable chunked prefill (legacy behavior)
llm = LLM("/path/to/model", chunked_prefill_size=0)
```
