"""Benchmark V4-Flash prefill length, decode batch size and long generations."""

import argparse
import json

import torch

from decode_benchmark import DecodeBenchmark
import v4_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--output", default="/tmp/v4_bench_full.json")
    args = parser.parse_args()

    model, tokenizer, config = v4_loader.load_inference(args.model_dir)
    benchmark = DecodeBenchmark(model, {"eager": frozenset()})
    device = benchmark.input_device
    memory = [torch.cuda.mem_get_info(dev) for dev in benchmark.devices]
    results = {"gpu_mem_GB": [round((total - free) / 1024**3, 1) for free, total in memory]}
    print(f"[mem] {results['gpu_mem_GB']}", flush=True)

    warmup = tokenizer("warmup", return_tensors="pt").input_ids.to(device)
    benchmark.time_call(model.generate, warmup, max_new_tokens=4, do_sample=False)
    print("[warm] done", flush=True)

    print("=== prefill 扫描 ===", flush=True)
    results["prefill"] = {}
    max_id = min(50000, config.vocab_size)
    for length in (128, 512, 1024, 2048):
        ids = torch.randint(min(1000, max_id - 1), max_id, (1, length), device=device)
        elapsed = benchmark.time_call(model, input_ids=ids)[1]
        throughput = length / elapsed
        results["prefill"][length] = {"s": round(elapsed, 2), "tok_s": round(throughput, 1)}
        print(f"  prefill {length} tokens: {elapsed:.2f}s = {throughput:.1f} tok/s", flush=True)

    print("=== batch 扫描 (32 new tokens each) ===", flush=True)
    results["decode_batch"] = {}
    for batch_size in (1, 2, 4, 8, 16):
        prompts = [f"test {index}" for index in range(batch_size)]
        batch = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left").to(device)
        result, elapsed = benchmark.time_call(model.generate, **batch, max_new_tokens=32, do_sample=False)
        steps = result.shape[1] - batch.input_ids.shape[1]
        throughput = steps * batch_size / elapsed
        per_step = elapsed / steps
        results["decode_batch"][batch_size] = {
            "aggregate_tok_s": round(throughput, 2), "s_per_step": round(per_step, 3),
            "total_s": round(elapsed, 1),
        }
        print(f"  batch={batch_size}: {throughput:.2f} tok/s 聚合 | {per_step*1000:.0f} ms/step", flush=True)

    print("=== 长生成 ===", flush=True)
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(device)
    results["long_gen"] = {}
    for requested in (64, 128, 256):
        result, elapsed = benchmark.time_call(model.generate, ids, max_new_tokens=requested, do_sample=False)
        generated = result.shape[1] - ids.shape[1]
        throughput = generated / elapsed
        results["long_gen"][requested] = {"s": round(elapsed, 1), "tok_s": round(throughput, 3)}
        print(f"  {generated} tokens: {elapsed:.1f}s = {throughput:.3f} tok/s", flush=True)

    # Keep the historical estimate in the JSON for comparison with previous reports.
    kv_per_token = (config.head_dim + 64) * 2 * config.num_hidden_layers
    free_bytes = sum(free for free, _ in memory)
    results["kv_cache"] = {
        "bytes_per_token": kv_per_token, "free_GB": round(free_bytes / 1024**3, 1),
        "est_max_context_tokens": free_bytes // kv_per_token,
    }
    print(f"=== KV 估算 ===\n  每 token KV: {kv_per_token} B\n"
          f"  理论最大上下文 ≈ {results['kv_cache']['est_max_context_tokens']:,} tokens", flush=True)
    with open(args.output, "w") as output:
        json.dump(results, output, ensure_ascii=False, indent=2)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
