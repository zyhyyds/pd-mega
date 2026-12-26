"""Full 8-DCU DeepSeek-V4-Flash INT8-W8A8 single-node benchmark and correctness check.

This is the full-model tier selected explicitly by the user (not PD separated).
It loads all 43 layers on 8 visible DCUs, runs qualitative generation checks,
compares fused decode backends against eager on real weights, and collects
prefill, decode, batch and long-generation performance data.
"""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from statistics import median, mean
from time import perf_counter
import traceback

import torch

from decode_benchmark import BACKENDS, DecodeBenchmark, parse_backends, prefill
import v4_loader


PROMPTS = [
    "The capital of France is",
    "1 + 1 =",
    "The sun rises in the",
    "Hello, my name is",
    "Water boils at",
    "Python is a",
    "DeepSeek-V4 is",
    "The quick brown fox jumps over",
]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def gpu_memory(benchmark):
    rows = []
    for dev in benchmark.devices:
        free, total = torch.cuda.mem_get_info(dev)
        rows.append({
            "device": str(dev),
            "name": torch.cuda.get_device_name(dev),
            "free_GiB": round(free / 1024**3, 2),
            "total_GiB": round(total / 1024**3, 2),
            "used_GiB": round((total - free) / 1024**3, 2),
        })
    return rows


def generate_text(model, tokenizer, prompt, device, max_new_tokens):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        started = perf_counter()
        result = model.generate(
            ids, max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
    new_ids = result[0, ids.shape[1]:].tolist()
    return {
        "prompt_tokens": int(ids.shape[1]),
        "new_token_ids": new_ids,
        "text": tokenizer.decode(new_ids, skip_special_tokens=False),
        "elapsed_s": round(elapsed, 3),
        "tokens_per_second": round(len(new_ids) / elapsed, 3),
    }


def compare_backends(benchmark, tokenizer, prompt, device, steps, rounds, repeated_tokens=0):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    if repeated_tokens and ids.shape[1] < repeated_tokens:
        repeats = (repeated_tokens + ids.shape[1] - 1) // ids.shape[1]
        ids = ids.repeat(1, repeats)[:, :repeated_tokens]
    ids = ids.to(device)
    cache, seed, prefill_s = prefill(benchmark.model, ids, benchmark.synchronize)
    print(
        f"[full-bench] prefill {ids.shape[1]} tokens in {prefill_s:.3f}s "
        f"first_token={seed.item()}",
        flush=True,
    )
    names = list(benchmark.backends)
    reference = "eager" if "eager" in names else names[0]

    references = {}
    agreement = {}
    for name in names:
        metrics, logits = benchmark.decode(
            name, deepcopy(cache), seed, min(2, steps),
            fixed_steps=True, capture_logits=True,
        )
        references[name] = {
            "metrics": metrics,
            "logits": logits,
            "logits_finite": bool(torch.isfinite(logits).all()),
        }
        if name != reference:
            diff = (logits - references[reference]["logits"]).abs()
            agreement[name] = {
                "same_tokens": metrics["token_ids"] == references[reference]["metrics"]["token_ids"],
                "first_logit_mae": round(float(diff.mean()), 8),
                "first_logit_max_abs": round(float(diff.max()), 8),
            }
            print(f"[full-bench] agreement {name} {json.dumps(agreement[name])}", flush=True)

    samples = {name: [] for name in names}
    round_rows = []
    for index in range(rounds):
        order = names[::-1] if index % 2 else names
        token_ids = {}
        round_metrics = {}
        for name in order:
            metrics, _ = benchmark.decode(name, deepcopy(cache), seed, steps, fixed_steps=True)
            samples[name].append(metrics["tokens_per_second"])
            token_ids[name] = metrics["token_ids"]
            round_metrics[name] = {
                "tokens_per_second": round(metrics["tokens_per_second"], 4),
                "seconds": round(metrics["seconds"], 4),
                "token_ids": metrics["token_ids"],
            }
            print(f"[full-bench] round {index + 1} {name} {json.dumps(round_metrics[name])}", flush=True)
        agreement_round = {
            name: token_ids[name] == token_ids[reference] for name in names
        }
        round_rows.append({"round": index + 1, "metrics": round_metrics, "same_tokens": agreement_round})
        print(f"[full-bench] round {index + 1} token_agreement {json.dumps(agreement_round)}", flush=True)

    medians = {name: median(values) for name, values in samples.items()}
    summary = {
        "prompt": prompt,
        "prompt_tokens": int(ids.shape[1]),
        "prefill_s": round(prefill_s, 4),
        "new_tokens": steps,
        "rounds": rounds,
        "backends": names,
        "median_tokens_per_second": {k: round(v, 4) for k, v in medians.items()},
        "samples": {k: [round(v, 4) for v in vs] for k, vs in samples.items()},
        "rounds_detail": round_rows,
        "agreement_vs_reference": agreement,
        "reference": reference,
    }
    if "eager" in medians:
        summary["speedup_vs_eager"] = {
            k: round(v / medians["eager"], 4) for k, v in medians.items()
        }
    print(f"[full-bench] summary {json.dumps(summary['median_tokens_per_second'])}", flush=True)
    return summary


def prefill_sweep(benchmark, config, device, lengths):
    results = {}
    for length in lengths:
        max_id = min(50000, int(config.vocab_size))
        ids = torch.randint(min(1000, max_id - 1), max_id, (1, length), device=device)
        try:
            _, elapsed = benchmark.time_call(
                benchmark.model, input_ids=ids, use_cache=False, logits_to_keep=1,
            )
            results[length] = {
                "seconds": round(elapsed, 3),
                "tokens_per_second": round(length / elapsed, 2),
            }
            print(
                f"[prefill] {length} tokens: {elapsed:.2f}s = {length / elapsed:.1f} tok/s",
                flush=True,
            )
        except Exception as error:
            results[length] = {"error": f"{type(error).__name__}: {error}"}
            print(f"[prefill] {length} failed: {error}", flush=True)
    return results


def batch_sweep(benchmark, tokenizer, device, batch_sizes, steps):
    results = {}
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_list = [
        "The capital of France is", "1 + 1 =", "Hello world", "The sun rises in the",
        "Water boils at", "Beijing is the capital of", "Two plus two equals", "Python is a",
        "The largest planet is", "A quick brown fox", "The sky is", "Machine learning is",
        "The ocean is", "In the beginning", "The weather today is", "DeepSeek V4 is",
    ]
    for batch_size in batch_sizes:
        prompts = prompt_list[:batch_size]
        batch = tokenizer(
            prompts, return_tensors="pt", padding=True, padding_side="left",
        ).to(device)
        try:
            result, elapsed = benchmark.time_call(
                benchmark.model.generate, **batch, max_new_tokens=steps,
                min_new_tokens=steps, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            generated = (result.shape[1] - batch.input_ids.shape[1]) * batch_size
            results[batch_size] = {
                "seconds": round(elapsed, 3),
                "generated_tokens_total": int(generated),
                "aggregate_tokens_per_second": round(generated / elapsed, 3),
                "seconds_per_step": round(elapsed / steps, 4),
            }
            print(
                f"[batch] batch={batch_size}, {steps} steps: "
                f"{generated / elapsed:.3f} aggregate tok/s, {elapsed:.2f}s",
                flush=True,
            )
        except Exception as error:
            results[batch_size] = {"error": f"{type(error).__name__}: {error}"}
            print(f"[batch] batch={batch_size} failed: {error}", flush=True)
    return results


def long_generation(benchmark, tokenizer, device, backends, requested_lengths):
    results = {}
    prompt = "The capital of France is"
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    for name in backends:
        results[name] = {}
        parts = parse_backends(name)[name]
        with ExitStack() as stack:
            if parts:
                for backend, wrapper in benchmark.wrappers.items():
                    if backend in parts:
                        stack.enter_context(wrapper.enabled())
            for length in requested_lengths:
                try:
                    result, elapsed = benchmark.time_call(
                        benchmark.model.generate, ids, max_new_tokens=length,
                        min_new_tokens=length, do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    generated = result.shape[1] - ids.shape[1]
                    results[name][length] = {
                        "seconds": round(elapsed, 2),
                        "tokens": int(generated),
                        "tokens_per_second": round(generated / elapsed, 3),
                    }
                    print(
                        f"[long] {name} {generated} tokens: "
                        f"{elapsed:.1f}s = {generated / elapsed:.3f} tok/s",
                        flush=True,
                    )
                except Exception as error:
                    results[name][length] = {"error": f"{type(error).__name__}: {error}"}
                    print(f"[long] {name} {length} failed: {error}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--output", default="/home/mega kernel/pd-mega/results/full8_int8_w8a8_2026-12-18.json")
    parser.add_argument("--backends", default="eager,megakernel,attn,hc,megakernel+attn+hc")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--qualitative-tokens", type=int, default=16)
    parser.add_argument("--prefill-lengths", default="128,512,1024,2048")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16")
    parser.add_argument("--batch-steps", type=int, default=32)
    parser.add_argument("--long-lengths", default="64,128,256")
    parser.add_argument("--long-backends", default="eager,megakernel+attn+hc")
    args = parser.parse_args()

    backends = parse_backends(args.backends)
    results = {
        "model": args.model_dir,
        "deployment": "single-node 8x BW1000, no PD separation",
        "timestamp": perf_counter(),
        "sections": {},
    }
    out = Path(args.output)

    started = perf_counter()
    model, tokenizer, config = v4_loader.load_inference(args.model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_seconds = perf_counter() - started
    benchmark = DecodeBenchmark(model, backends)
    results["load_seconds"] = round(load_seconds, 1)
    results["gpu_memory"] = gpu_memory(benchmark)
    results["config"] = {
        "model_type": config.model_type,
        "num_hidden_layers": config.num_hidden_layers,
        "hidden_size": config.hidden_size,
        "moe_intermediate_size": config.moe_intermediate_size,
        "n_routed_experts": config.n_routed_experts,
        "num_experts_per_tok": config.num_experts_per_tok,
        "vocab_size": config.vocab_size,
        "backends": list(backends),
    }
    print(
        f"[load] complete in {load_seconds:.1f}s; GPU memory {json.dumps(results['gpu_memory'])}",
        flush=True,
    )
    write_json(out, results)

    # Qualitative generation on eager first to judge model correctness directly.
    qualitative = {}
    for prompt in PROMPTS:
        try:
            row = generate_text(
                model, tokenizer, prompt, benchmark.input_device, args.qualitative_tokens,
            )
            qualitative[prompt] = row
            print(f"[gen] {prompt!r} -> {row['text']!r} ({row['elapsed_s']}s)", flush=True)
        except Exception as error:
            qualitative[prompt] = {"error": f"{type(error).__name__}: {error}"}
            print(f"[gen] {prompt!r} failed: {error}", flush=True)
            traceback.print_exc()
    results["sections"]["qualitative"] = qualitative
    write_json(out, results)

    # Main decode comparison across eager and fused backends.
    try:
        results["sections"]["decode_compare"] = compare_backends(
            benchmark, tokenizer, PROMPTS[0], benchmark.input_device,
            args.new_tokens, args.rounds,
        )
    except Exception as error:
        results["sections"]["decode_compare"] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        print(f"[full-bench] decode_compare failed: {error}", flush=True)
        traceback.print_exc()
    write_json(out, results)

    # Decode after a 132-token prompt crossing CSA/HCA compression windows.
    try:
        results["sections"]["window_crossing_compare"] = compare_backends(
            benchmark, tokenizer, PROMPTS[0], benchmark.input_device,
            8, 1, repeated_tokens=132,
        )
    except Exception as error:
        results["sections"]["window_crossing_compare"] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        print(f"[full-bench] window_crossing_compare failed: {error}", flush=True)
        traceback.print_exc()
    write_json(out, results)

    # Prefill sweep.
    try:
        lengths = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
        results["sections"]["prefill"] = prefill_sweep(
            benchmark, config, benchmark.input_device, lengths,
        )
    except Exception as error:
        results["sections"]["prefill"] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        traceback.print_exc()
    write_json(out, results)

    # Batch scaling with eager path.
    try:
        batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
        results["sections"]["batch"] = batch_sweep(
            benchmark, tokenizer, benchmark.input_device, batch_sizes, args.batch_steps,
        )
    except Exception as error:
        results["sections"]["batch"] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        traceback.print_exc()
    write_json(out, results)

    # Long single-request generation.
    try:
        long_lengths = [int(x) for x in args.long_lengths.split(",") if x.strip()]
        long_backends = [x.strip() for x in args.long_backends.split(",") if x.strip()]
        results["sections"]["long_generation"] = long_generation(
            benchmark, tokenizer, benchmark.input_device, long_backends, long_lengths,
        )
    except Exception as error:
        results["sections"]["long_generation"] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()}
        traceback.print_exc()
    write_json(out, results)

    # Final memory snapshot and KV cache estimate.
    results["final_gpu_memory"] = gpu_memory(benchmark)
    kv_per_token = (config.head_dim + 64) * 2 * config.num_hidden_layers
    free_bytes = sum(
        torch.cuda.mem_get_info(dev)[0] for dev in benchmark.devices
    )
    results["kv_cache"] = {
        "bytes_per_token": kv_per_token,
        "free_GiB": round(free_bytes / 1024**3, 2),
        "est_max_context_tokens": int(free_bytes // kv_per_token),
    }
    write_json(out, results)
    print(f"[DONE] report saved to {out}", flush=True)


if __name__ == "__main__":
    main()
