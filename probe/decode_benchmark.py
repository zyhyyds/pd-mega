"""Shared decode timing and coverage checks for the local and PD probes."""

from contextlib import ExitStack
from copy import deepcopy
from importlib import import_module
import json
from statistics import median
from time import perf_counter

import torch

BACKENDS = {
    "megakernel": ("megakernel_decode", "MegakernelDecode", 1),
    "attn": ("attention_decode", "AttentionDecode", 1),
    "hc": ("hc_decode", "HyperConnectionDecode", 2),
}


def parse_backends(value):
    result = {}
    for label in value.split(","):
        parts = frozenset(label.strip().split("+"))
        if parts == {"eager"}:
            name, parts = "eager", frozenset()
        elif parts <= BACKENDS.keys() and len(parts) == len(label.split("+")):
            name = "+".join(part for part in BACKENDS if part in parts)
        else:
            raise ValueError(f"Unknown backend: {label!r}")
        if name in result:
            raise ValueError(f"Duplicate backend: {name}")
        result[name] = parts
    return result


def emit(prefix, event, metrics):
    print(f"{prefix} {event} " + json.dumps(metrics), flush=True)


class DecodeBenchmark:
    def __init__(self, model, backends):
        self.model = model
        self.backends = backends
        self.wrappers = {}
        layers = model.model.layers
        self.num_layers = len(layers)
        self.input_device = model.model.embed_tokens.weight.device
        devices = {self.input_device, *(next(layer.parameters()).device for layer in layers)}
        self.devices = sorted(devices, key=lambda device: (device.type, device.index or 0))
        active = frozenset().union(*backends.values())
        for name, (module, cls, _) in BACKENDS.items():
            if name in active:
                self.wrappers[name] = getattr(import_module(module), cls)()

    def synchronize(self):
        for device in self.devices:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    @torch.no_grad()
    def time_call(self, function, *args, **kwargs):
        self.synchronize()
        started = perf_counter()
        result = function(*args, **kwargs)
        self.synchronize()
        return result, perf_counter() - started

    @torch.no_grad()
    def decode(self, name, cache, seed, steps, *, fixed_steps, capture_logits=False):
        if steps < 1:
            raise ValueError("Decode requires at least one step")
        mask = torch.ones(
            (seed.shape[0], cache.get_seq_length() + seed.shape[1]),
            device=seed.device, dtype=torch.long,
        )
        active = self.backends[name]
        before = {}
        shared_before = None
        generation_options = {"min_new_tokens": steps} if fixed_steps else {}
        with ExitStack() as stack:
            for backend in BACKENDS:
                if backend in active:
                    wrapper = self.wrappers[backend]
                    before[backend] = wrapper.calls
                    wrapper.layers.clear()
                    if backend == "megakernel" and hasattr(wrapper, "shared_calls"):
                        shared_before = wrapper.shared_calls
                        wrapper.shared_layers.clear()
                    if backend == "attn":
                        compressor_before = wrapper.compressor_calls
                        wrapper.compressor_layers.clear()
                    stack.enter_context(wrapper.enabled())
            result, elapsed = self.time_call(
                self.model.generate,
                input_ids=seed, past_key_values=cache, attention_mask=mask,
                max_new_tokens=steps, do_sample=False, return_dict_in_generate=True,
                output_logits=capture_logits, **generation_options,
            )
        tokens = result.sequences[0, seed.shape[1]:].tolist()
        if fixed_steps and len(tokens) != steps:
            raise RuntimeError(f"{name}: generated {len(tokens)} of {steps} requested tokens")
        metrics = {
            "backend": name, "seconds": elapsed, "tokens": len(tokens),
            "tokens_per_second": len(tokens) / elapsed, "token_ids": tokens,
        }
        for backend in BACKENDS:
            calls, layers = 0, 0
            if backend in active:
                wrapper = self.wrappers[backend]
                calls = wrapper.calls - before[backend]
                layers = len(wrapper.layers)
                expected = self.num_layers * BACKENDS[backend][2]
                if layers != expected or calls != expected * len(tokens):
                    raise RuntimeError(f"{backend}: unexpected coverage ({calls} calls, {layers} modules)")
                if backend == "attn":
                    metrics["compressor_calls"] = wrapper.compressor_calls - compressor_before
                    metrics["compressor_modules"] = len(wrapper.compressor_layers)
            metrics[f"{backend}_calls"] = calls
            metrics[f"{backend}_layers"] = layers
        if shared_before is not None:
            wrapper = self.wrappers["megakernel"]
            shared_calls = wrapper.shared_calls - shared_before
            shared_layers = len(wrapper.shared_layers)
            expected = self.num_layers
            if shared_layers != expected or shared_calls != expected * len(tokens):
                raise RuntimeError(
                    f"megakernel shared expert: unexpected coverage "
                    f"({shared_calls} calls, {shared_layers} modules)"
                )
            metrics["megakernel_shared_calls"] = shared_calls
            metrics["megakernel_shared_layers"] = shared_layers
        logits = result.logits[0].float().cpu() if capture_logits else None
        return metrics, logits

    def compare(self, cache, seed, steps, rounds, prefix):
        names = tuple(self.backends)
        reference = "eager" if "eager" in self.backends else names[0]
        reference_metrics, reference_logits = self.decode(
            reference, deepcopy(cache), seed, min(2, steps), fixed_steps=True, capture_logits=True,
        )
        if not torch.isfinite(reference_logits).all():
            raise RuntimeError(f"{reference}: non-finite first-token logits")
        for name in names:
            if name == reference:
                continue
            metrics, logits = self.decode(
                name, deepcopy(cache), seed, min(2, steps), fixed_steps=True, capture_logits=True,
            )
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"{name}: non-finite first-token logits")
            difference = (logits - reference_logits).abs()
            emit(prefix, "agreement", {
                "backend": name, "reference": reference,
                "same_warmup_tokens": metrics["token_ids"] == reference_metrics["token_ids"],
                "first_logit_mae": difference.mean().item(),
                "first_logit_max_abs": difference.max().item(),
            })
        samples = {name: [] for name in names}
        for index in range(rounds):
            order = names[::-1] if index % 2 else names
            token_ids = {}
            for name in order:
                metrics, _ = self.decode(name, deepcopy(cache), seed, steps, fixed_steps=True)
                token_ids[name] = metrics["token_ids"]
                samples[name].append(metrics["tokens_per_second"])
                emit(prefix, "sample", {"round": index + 1, **metrics})
            emit(prefix, "token agreement", {
                "round": index + 1, "reference": reference,
                "same_tokens": {name: ids == token_ids[reference] for name, ids in token_ids.items()},
            })
        medians = {name: median(values) for name, values in samples.items()}
        summary = {"rounds": rounds, "new_tokens_per_sample": steps, "median_tokens_per_second": medians}
        if "eager" in medians:
            summary["speedup_vs_eager"] = {name: value / medians["eager"] for name, value in medians.items()}
        emit(prefix, "summary", summary)
        return summary


@torch.no_grad()
def prefill(model, input_ids, synchronize):
    synchronize()
    started = perf_counter()
    result = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    seed = result.logits[:, -1].argmax(dim=-1, keepdim=True).to(input_ids.device)
    synchronize()
    return result.past_key_values, seed, perf_counter() - started
