"""Single-device A/B benchmark using selected real V4-Flash expert weights."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

from megakernel_decode import MegakernelDecode
from v4_loader import MODEL, apply_patches


def load_experts(root, config, layer, expert_ids, device):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    n = len(expert_ids)
    h, i = config.hidden_size, config.intermediate_size
    # Pack only the experts we will actually route to. The eager router retains
    # the full expert count for its one-hot calculation.
    experts = SimpleNamespace(
        num_experts=config.num_local_experts,
        limit=config.swiglu_limit,
        gate_up_proj=torch.empty((n, 2 * i, h), dtype=torch.int8, device=device),
        gate_up_scale=torch.empty((n, 2 * i, 1), dtype=torch.float32, device=device),
        down_proj=torch.empty((n, h, i), dtype=torch.int8, device=device),
        down_scale=torch.empty((n, h, 1), dtype=torch.float32, device=device),
    )
    read_bytes = 0
    with ExitStack() as stack:
        shards = {}
        for slot, expert_id in enumerate(expert_ids):
            prefix = f"layers.{layer}.ffn.experts.{expert_id}"
            parts = (
                ("w1", experts.gate_up_proj[slot, :i], experts.gate_up_scale[slot, :i]),
                ("w3", experts.gate_up_proj[slot, i:], experts.gate_up_scale[slot, i:]),
                ("w2", experts.down_proj[slot], experts.down_scale[slot]),
            )
            for name, weight, scale in parts:
                for kind, target in (("weight", weight), ("scale", scale)):
                    key = f"{prefix}.{name}.{kind}"
                    shard_name = index[key]
                    if shard_name not in shards:
                        shards[shard_name] = stack.enter_context(
                            safe_open(root / shard_name, framework="pt", device="cpu")
                        )
                    tensor = shards[shard_name].get_tensor(key)
                    if tensor.shape != target.shape or tensor.dtype != target.dtype:
                        raise ValueError(f"Unexpected weight format for {key}")
                    read_bytes += tensor.numel() * tensor.element_size()
                    target.copy_(tensor)
    return experts, read_bytes


def reference_fp32(experts, x, route_slots, route_weights):
    result = torch.zeros_like(x, dtype=torch.float32)
    x = x.float()
    for position, slot in enumerate(route_slots):
        gate_up = experts.gate_up_proj[slot].float() * experts.gate_up_scale[slot]
        down = experts.down_proj[slot].float() * experts.down_scale[slot]
        gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
        activated = F.silu(gate.clamp(max=experts.limit)) * up.clamp(-experts.limit, experts.limit)
        result += F.linear(activated, down) * route_weights[0, position]
    return result.bfloat16().float()


def quantize_int8_activation(x):
    scale = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.round(x.float() / scale).clamp(-128, 127)
    return q, scale


def reference_int8_w8a8(experts, x, route_slots, route_weights):
    """Exact per-token W8A8 reference: int8 activations/weights with f32 scales."""
    result = torch.zeros_like(x, dtype=torch.float32)
    xq, x_scale = quantize_int8_activation(x)
    for position, slot in enumerate(route_slots):
        gate_up = F.linear(xq.double(), experts.gate_up_proj[slot].double()).float()
        gate_up = gate_up * x_scale * experts.gate_up_scale[slot].float().squeeze(-1)
        gate, up = gate_up.chunk(2, dim=-1)
        activated = F.silu(gate.clamp(max=experts.limit)) * up.clamp(-experts.limit, experts.limit)
        aq, a_scale = quantize_int8_activation(activated)
        down = F.linear(aq.double(), experts.down_proj[slot].double()).float()
        down = down * a_scale * experts.down_scale[slot].float().squeeze(-1)
        result += down * route_weights[0, position]
    return result.bfloat16().float()


def relative_mae(actual, reference):
    return ((actual.float() - reference).abs().mean() / reference.abs().mean().clamp_min(1e-7)).item()


def measure(fn, experts, cases, iterations, device):
    torch.cuda.synchronize(device)
    started = perf_counter()
    for iteration in range(iterations):
        fn(experts, *cases[iteration % len(cases)])
    torch.cuda.synchronize(device)
    return (perf_counter() - started) * 1000 / iterations


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(MODEL))
    parser.add_argument("--layer", type=int, default=10)
    parser.add_argument("--cases", type=int, default=2, help="Number of disjoint expert sets")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20, help="Calls per sample")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    routes = config.num_experts_per_tok
    if not 0 <= args.layer < config.num_hidden_layers:
        parser.error("--layer is outside the checkpoint")
    if min(args.cases, args.rounds, args.iters) <= 0 or args.cases * routes > config.num_local_experts:
        parser.error("Use positive --cases, --rounds and --iters with enough disjoint experts")
    if args.iters % args.cases:
        parser.error("--iters must be a multiple of --cases")
    if torch.cuda.device_count() != 1:
        parser.error("Expose one DCU using HIP_VISIBLE_DEVICES before running the benchmark")

    generator = torch.Generator().manual_seed(args.seed)
    expert_ids = torch.randperm(config.num_local_experts, generator=generator)[:args.cases * routes].tolist()
    device = torch.device("cuda:0")
    torch.zeros(1024, device=device)
    apply_patches()
    start = perf_counter()
    experts, read_bytes = load_experts(args.model_dir, config, args.layer, expert_ids, device)
    torch.cuda.synchronize(device)
    print(json.dumps({
        "layer": args.layer, "device": torch.cuda.get_device_name(device), "tokens": 1,
        "total_experts": config.num_local_experts, "routes_per_token": routes,
        "hidden": config.hidden_size, "intermediate": config.intermediate_size,
        "expert_ids": expert_ids, "weight_mib_read": read_bytes / 2**20,
        "load_seconds": perf_counter() - start,
    }), flush=True)

    implementation = {"eager": DeepseekV4Experts.forward}
    start = perf_counter()
    implementation["megakernel"] = MegakernelDecode()
    print(json.dumps({"extension_build_seconds": perf_counter() - start}), flush=True)
    cases = []
    for case in range(args.cases):
        slots = list(range(case * routes, (case + 1) * routes))
        x = (torch.randn((1, config.hidden_size), generator=generator) * 0.1).to(device, torch.bfloat16)
        ids = torch.tensor([slots], device=device, dtype=torch.long)
        weights = torch.rand((1, routes), generator=generator).to(device)
        weights = weights / weights.sum()
        cases.append((x, ids, weights))
        reference = reference_fp32(experts, x, slots, weights)
        reference_w8a8 = reference_int8_w8a8(experts, x, slots, weights)
        errors = {"vs_fp32": {}, "vs_w8a8": {}}
        for name, fn in implementation.items():
            actual = fn(experts, x, ids, weights)
            if not torch.isfinite(actual).all():
                raise RuntimeError(f"{name} returned non-finite output for case {case}")
            errors["vs_fp32"][name] = relative_mae(actual, reference)
            errors["vs_w8a8"][name] = relative_mae(actual, reference_w8a8)
        if not torch.isfinite(reference_w8a8).all() or errors["vs_w8a8"]["megakernel"] > 0.005:
            raise RuntimeError(f"Case {case} failed the W8A8 reference check: {errors}")
        print(json.dumps({"case": case, "relative_mae": errors}), flush=True)

    for fn in implementation.values():
        for case in cases:
            for _ in range(3):
                fn(experts, *case)
    names = tuple(implementation)
    samples = {name: [] for name in names}
    for trial in range(args.rounds):
        for name in names if trial % 2 == 0 else reversed(names):
            elapsed = measure(implementation[name], experts, cases, args.iters, device)
            samples[name].append(elapsed)
            print(json.dumps({"round": trial + 1, "backend": name, "ms_per_call": elapsed}), flush=True)
    medians = {name: median(values) for name, values in samples.items()}
    print(json.dumps({
        "median_ms_per_call": medians, "speedup_vs_eager": medians["eager"] / medians["megakernel"],
        "rounds": args.rounds, "calls_per_sample": args.iters,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
    }), flush=True)


if __name__ == "__main__":
    main()
