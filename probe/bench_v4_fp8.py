"""Run the short V4-Flash prefill and decode benchmark."""

import argparse
import json
from statistics import mean

import torch

from decode_benchmark import DecodeBenchmark
import v4_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--output", default="/tmp/v4_bench_result.json")
    args = parser.parse_args()

    model, tokenizer, config = v4_loader.load_inference(args.model_dir)
    benchmark = DecodeBenchmark(model, {"eager": frozenset()})
    device = benchmark.input_device
    memory = [torch.cuda.mem_get_info(dev) for dev in benchmark.devices]
    used_gib = [round((total - free) / 1024**3, 1) for free, total in memory]
    for index, used in enumerate(used_gib):
        print(f"[mem] GPU{index}: used={used:.1f}GB", flush=True)
    results = {
        "model": "DeepSeek-V4-Flash-Channel-INT8-w8a8",
        "deployment": f"{len(memory)}x {torch.cuda.get_device_name(device)}, FP8 weights, {config.num_hidden_layers} layers",
        "gpu_mem_GB": used_gib,
    }

    prompt = "The capital of France is"
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    elapsed = benchmark.time_call(model, input_ids=ids)[1]
    results["prefill_s"] = round(elapsed, 3)
    print(f"[bench1] prefill ({ids.shape[1]} tokens): {elapsed:.3f}s", flush=True)

    rates = []
    for run in range(3):
        result, elapsed = benchmark.time_call(model.generate, ids, max_new_tokens=32, do_sample=False)
        generated = result.shape[1] - ids.shape[1]
        rate = generated / elapsed
        rates.append(rate)
        print(f"[bench2] run{run+1}: {generated} tokens in {elapsed:.1f}s = {rate:.3f} tok/s", flush=True)
    results["single_req_tok_s"] = round(mean(rates), 3)
    results["single_req_runs"] = [round(rate, 3) for rate in rates]

    prompts = [
        prompt, "1+1=", "Hello world", "The sun rises in the", "Water boils at",
        "Beijing is the capital of", "Two plus two equals", "Python is a",
    ]
    batch = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left").to(device)
    result, elapsed = benchmark.time_call(model.generate, **batch, max_new_tokens=32, do_sample=False)
    generated = (result.shape[1] - batch.input_ids.shape[1]) * len(prompts)
    results["batch8_total_tok_s"] = round(generated / elapsed, 3)
    results["batch8_time_s"] = round(elapsed, 2)
    print(f"[bench3] batch=8: {generated} tokens in {elapsed:.1f}s = {generated/elapsed:.3f} tok/s", flush=True)

    result, elapsed = benchmark.time_call(model.generate, ids, max_new_tokens=128, do_sample=False)
    generated = result.shape[1] - ids.shape[1]
    results["long_128tok_s"] = round(elapsed, 2)
    results["long_128tok_s_tok_s"] = round(generated / elapsed, 3)
    print(f"[bench4] {generated} tokens in {elapsed:.1f}s = {generated/elapsed:.3f} tok/s", flush=True)

    report = json.dumps(results, ensure_ascii=False, indent=2)
    with open(args.output, "w") as output:
        output.write(report)
    print("BENCH_DONE", flush=True)
    print(report, flush=True)


if __name__ == "__main__":
    main()
