"""Profile one eager decode token with nested component timings."""

import argparse
from collections import defaultdict
from functools import wraps
import json

import torch
from transformers import AutoTokenizer

from decode_benchmark import DecodeBenchmark, prefill
import v4_loader


def add_timing(module, label, device, stats):
    original = module.forward

    @wraps(original)
    def forward(*args, **kwargs):
        stream = torch.cuda.current_stream(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        result = original(*args, **kwargs)
        end.record(stream)
        end.synchronize()
        stats[label].append(start.elapsed_time(end))
        return result

    module.forward = forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    args = parser.parse_args()

    v4_loader.apply_patches()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model, _, _ = v4_loader.load_model(args.model_dir)
    v4_loader.wrap_move(model)
    model.eval()
    benchmark = DecodeBenchmark(model, {"eager": frozenset()})
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(benchmark.input_device)
    cache, seed, _ = prefill(model, ids, benchmark.synchronize)
    stats = defaultdict(list)
    for layer in model.model.layers:
        device = next(layer.parameters()).device
        attention = layer.self_attn
        modules = {
            "layer_total": layer, "hc_attn": layer.attn_hc, "hc_ffn": layer.ffn_hc,
            "attn_total": attention, "mlp_total": layer.mlp, "mlp_experts": layer.mlp.experts,
            "mlp_shared": layer.mlp.shared_experts, "mlp_router": layer.mlp.gate,
        }
        for name in ("q_a_proj", "q_a_norm", "q_b_proj", "kv_proj", "kv_norm", "o_a_proj", "o_b_proj"):
            modules[f"attn_{name}"] = getattr(attention, name)
        if attention.compressor is not None:
            modules["attn_compressor_total"] = attention.compressor
            if hasattr(attention.compressor, "indexer"):
                modules["attn_indexer"] = attention.compressor.indexer
                modules["attn_indexer_scorer"] = attention.compressor.indexer.scorer
        for label, module in modules.items():
            add_timing(module, label, device, stats)
    for label, module in (
        ("hc_head", model.model.hc_head), ("final_norm", model.model.norm), ("lm_head", model.lm_head),
    ):
        add_timing(module, label, benchmark.input_device, stats)

    metrics, _ = benchmark.decode("eager", cache, seed, 1, fixed_steps=True)
    print(f"[prof] instrumented_wall_ms {metrics['seconds'] * 1000:.2f}", flush=True)
    for label, samples in sorted(stats.items(), key=lambda item: -sum(item[1])):
        print("[prof] " + json.dumps({"label": label, "ms": sum(samples), "calls": len(samples)}), flush=True)
    print("PROFILE_DONE", flush=True)


if __name__ == "__main__":
    main()
