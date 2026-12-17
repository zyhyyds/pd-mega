"""Receive a V4 prefill cache and decode on its original prompt state."""

import argparse
from time import perf_counter, sleep

import torch
from transformers import AutoTokenizer, DynamicCache

from decode_benchmark import DecodeBenchmark, emit, parse_backends
import kv_transport as kvt
import v4_loader


def receive_cache(args):
    deadline = perf_counter() + args.timeout
    while True:
        started = perf_counter()
        try:
            layers, request = kvt.fetch_kv(args.peer_host, args.port, timeout=args.timeout)
            return layers, request, perf_counter() - started
        except ConnectionRefusedError:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise
            print(f"[D] waiting for {args.peer_host}:{args.port}", flush=True)
            sleep(min(5, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--peer-host", required=True)
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--moe-backend", choices=("eager", "megakernel", "compare"), default="eager")
    parser.add_argument("--attn-backend", choices=("eager", "fused"), default="eager")
    parser.add_argument("--hc-backend", choices=("eager", "fused"), default="eager")
    parser.add_argument("--backends", help="Compare comma-separated backend combinations")
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or not args.timeout > 0:
        parser.error("invalid port or timeout")
    if args.new_tokens < 1 or args.rounds < 1:
        parser.error("--new-tokens and --rounds must be positive")
    compare = args.backends is not None or args.moe_backend == "compare"
    extras = [name for name, flag in (("attn", args.attn_backend), ("hc", args.hc_backend)) if flag == "fused"]
    eager_moe = "+".join(extras) or "eager"
    fused_moe = "+".join(["megakernel", *extras])
    if args.backends is not None:
        spec = args.backends
    elif compare:
        spec = f"{eager_moe},{fused_moe}"
    else:
        spec = fused_moe if args.moe_backend == "megakernel" else eager_moe
    try:
        backends = parse_backends(spec)
    except ValueError as error:
        parser.error(str(error))

    checkpoint_id = v4_loader.checkpoint_id(args.model_dir)
    v4_loader.apply_patches()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model, _, config = v4_loader.load_model(args.model_dir)
    v4_loader.wrap_move(model)
    model.eval()
    benchmark = DecodeBenchmark(model, backends)
    print("[D] ready", flush=True)

    layers, request, elapsed = receive_cache(args)
    if request.get("checkpoint_id") != checkpoint_id:
        raise ValueError("Prefill and decode use different checkpoint indexes or model configs")
    first_token, prompt_len = request.get("first_token_id"), request.get("prompt_len")
    if type(first_token) is not int or not 0 <= first_token < config.vocab_size:
        raise ValueError("Invalid first token in the prefill request")
    if type(prompt_len) is not int or prompt_len < 1:
        raise ValueError("Invalid prompt length in the prefill request")
    size_mib = kvt.payload_bytes(layers) / 1024**2
    print(f"[D] KV received: {elapsed:.3f}s ({size_mib / elapsed:.1f} MiB/s), prompt_len={prompt_len}", flush=True)

    cache = DynamicCache(config=config)
    started = perf_counter()
    kvt.restore_cache(cache, layers, lambda index: next(model.model.layers[index].parameters()).device)
    del layers
    benchmark.synchronize()
    if any(layer.get_seq_length() != prompt_len for layer in cache.layers):
        raise ValueError("Restored cache layer length does not match the prefill request")
    print(f"[D] cache restore: {perf_counter() - started:.3f}s", flush=True)

    seed = torch.tensor([[first_token]], device=benchmark.input_device)
    if compare:
        benchmark.compare(cache, seed, args.new_tokens, args.rounds, "[D] decode")
    else:
        metrics, _ = benchmark.decode(next(iter(backends)), cache, seed, args.new_tokens, fixed_steps=False)
        emit("[D] decode", "sample", metrics)
        print(f"[D] continuation: {tokenizer.decode(metrics['token_ids'])[:300]!r}", flush=True)
    print("D_DONE", flush=True)


if __name__ == "__main__":
    main()
