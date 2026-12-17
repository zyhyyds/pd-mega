"""Prefill a V4 prompt and serve its cache to the decode node."""

import argparse

from transformers import AutoTokenizer

from decode_benchmark import DecodeBenchmark, prefill
import kv_transport as kvt
import v4_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--dump-only", action="store_true")
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or not args.timeout > 0:
        parser.error("invalid port or timeout")

    checkpoint_id = v4_loader.checkpoint_id(args.model_dir)
    v4_loader.apply_patches()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model, _, _ = v4_loader.load_model(args.model_dir)
    v4_loader.wrap_move(model)
    model.eval()
    benchmark = DecodeBenchmark(model, {"eager": frozenset()})
    print("[P] ready", flush=True)
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(benchmark.input_device)
    cache, seed, elapsed = prefill(model, ids, benchmark.synchronize)
    prompt_len, first_token = ids.shape[1], seed.item()
    print(
        f"[P] prefill {prompt_len} tokens: {elapsed:.3f}s, "
        f"first_token={first_token} ({tokenizer.decode([first_token])!r})", flush=True,
    )

    layers = kvt.dump_cache(cache)
    request = {"checkpoint_id": checkpoint_id, "prompt_len": prompt_len, "first_token_id": first_token}
    size_mib = kvt.payload_bytes(layers) / 1024**2
    print(f"[P] KV dump: {len(layers)} layers, {size_mib:.1f} MiB", flush=True)
    if args.dump_only:
        print("P_DUMP_DONE", flush=True)
        return
    print(f"[P] waiting for decode node at {args.host}:{args.port}", flush=True)
    elapsed, address = kvt.serve_kv(args.host, args.port, layers, request, timeout=args.timeout)
    print(f"[P] sent to {address}: {elapsed:.3f}s ({size_mib / elapsed:.1f} MiB/s)", flush=True)
    print("P_DONE", flush=True)


if __name__ == "__main__":
    main()
