"""Single-node eager and fused decode comparison."""

import argparse

from transformers import AutoTokenizer

from decode_benchmark import DecodeBenchmark, parse_backends, prefill
import v4_loader


def add_local_options(parser, *, rounds=3):
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=rounds)


def run_local(parser, args, backends):
    if args.new_tokens < 1 or args.rounds < 1:
        parser.error("--new-tokens and --rounds must be positive")
    try:
        backends = parse_backends(backends)
    except ValueError as error:
        parser.error(str(error))
    v4_loader.apply_patches()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model, _, _ = v4_loader.load_model(args.model_dir)
    v4_loader.wrap_move(model)
    model.eval()
    benchmark = DecodeBenchmark(model, backends)
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(benchmark.input_device)
    cache, seed, elapsed = prefill(model, ids, benchmark.synchronize)
    print(f"[bench] prefill {ids.shape[1]} tokens {elapsed:.3f}s first={seed.item()}", flush=True)
    benchmark.compare(cache, seed, args.new_tokens, args.rounds, "[bench]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_local_options(parser)
    parser.add_argument("--backends", default="eager,megakernel,attn,megakernel+attn")
    args = parser.parse_args()
    run_local(parser, args, args.backends)
    print("LOCAL_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
