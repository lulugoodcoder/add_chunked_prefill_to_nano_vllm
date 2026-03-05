"""
Benchmark chunked prefill vs legacy prefill.
Measures throughput, latency, and peak GPU memory across chunk sizes.

Usage:
    python benchmark.py
"""
import os
import gc
import atexit
import time
import threading
import torch
from transformers import AutoTokenizer
from nanovllm import LLM, SamplingParams


MODEL_PATH = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
MAX_TOKENS = 128

PROMPTS = [
    "What is the capital of France?",
    "Explain quantum entanglement in simple terms.",
    "Write a Python function to reverse a linked list.",
    "List all prime numbers within 100.",
    "What are the main differences between TCP and UDP?",
    "Summarize the French Revolution in three sentences.",
    "How does backpropagation work in neural networks?",
    "Write a haiku about the ocean.",
]

CHUNK_SIZES = [0, 1, 64, 512]   # 0 = legacy (no chunking)


def run_benchmark(path, chunk_size, prompts, tokenizer):
    label = f"chunked_prefill_size={chunk_size}" if chunk_size > 0 else "legacy (size=0)"
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    sampling_params = SamplingParams(temperature=0.6, max_tokens=MAX_TOKENS)

    llm = LLM(path, enforce_eager=True, chunked_prefill_size=chunk_size)

    # Warm up memory stats
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # Memory sampling thread
    mem_timeline = []
    stop_event = threading.Event()

    def sample_memory():
        while not stop_event.is_set():
            mem_timeline.append((
                time.perf_counter(),
                torch.cuda.memory_allocated() / 1e9,
            ))
            time.sleep(0.05)

    for p, sp in zip(formatted, [sampling_params] * len(formatted)):
        llm.add_request(p, sp)

    mem_thread = threading.Thread(target=sample_memory, daemon=True)
    mem_thread.start()

    # Step loop — track prefill and decode separately
    prefill_tokens = 0
    prefill_time  = 0.0
    decode_tokens = 0
    decode_time   = 0.0
    t_first_token = None
    t_start = time.perf_counter()

    while not llm.is_finished():
        t0 = time.perf_counter()
        seqs, chunk_sizes_sched = llm.scheduler.schedule()
        token_ids = llm.model_runner.call("run", seqs, chunk_sizes_sched)
        llm.scheduler.postprocess(seqs, chunk_sizes_sched, token_ids)
        finished = [seq for seq in seqs if seq.is_finished]
        t1 = time.perf_counter()

        is_prefill_step = any(seq.is_prefill or cs > 1 for seq, cs in zip(seqs, chunk_sizes_sched))
        step_tokens = sum(chunk_sizes_sched)

        if is_prefill_step:
            prefill_tokens += step_tokens
            prefill_time   += t1 - t0
        else:
            decode_tokens += step_tokens
            decode_time   += t1 - t0
            if t_first_token is None:
                t_first_token = t1 - t_start

    t_total = time.perf_counter() - t_start
    stop_event.set()
    mem_thread.join()

    peak_mem = torch.cuda.max_memory_allocated() / 1e9
    prefill_tput = prefill_tokens / prefill_time  if prefill_time  > 0 else 0
    decode_tput  = decode_tokens  / decode_time   if decode_time   > 0 else 0

    print(f"  Total time        : {t_total:.2f}s")
    print(f"  Time to 1st token : {t_first_token:.2f}s" if t_first_token else "  Time to 1st token : N/A")
    print(f"  Prefill throughput: {prefill_tput:.0f} tok/s  ({prefill_tokens} tokens in {prefill_time:.2f}s)")
    print(f"  Decode  throughput: {decode_tput:.0f} tok/s  ({decode_tokens} tokens in {decode_time:.2f}s)")
    print(f"  Peak GPU memory   : {peak_mem:.2f} GB")

    result = {
        "label":          label,
        "chunk_size":     chunk_size,
        "total_time":     t_total,
        "ttft":           t_first_token,
        "prefill_tput":   prefill_tput,
        "decode_tput":    decode_tput,
        "peak_mem_gb":    peak_mem,
        "mem_timeline":   mem_timeline,
    }

    atexit.unregister(llm.exit)
    llm.exit()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    return result


def print_summary(results):
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    header = f"{'Config':<25} {'Total(s)':>8} {'TTFT(s)':>8} {'Prefill':>10} {'Decode':>10} {'Peak Mem':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        ttft = f"{r['ttft']:.2f}" if r["ttft"] else "N/A"
        print(
            f"{r['label']:<25} "
            f"{r['total_time']:>8.2f} "
            f"{ttft:>8} "
            f"{r['prefill_tput']:>9.0f}t/s "
            f"{r['decode_tput']:>9.0f}t/s "
            f"{r['peak_mem_gb']:>8.2f}GB"
        )


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    results = []
    for chunk_size in CHUNK_SIZES:
        r = run_benchmark(MODEL_PATH, chunk_size, PROMPTS, tokenizer)
        results.append(r)
    print_summary(results)


if __name__ == "__main__":
    main()
