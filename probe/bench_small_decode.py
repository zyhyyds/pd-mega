"""Single-DCU 3-layer real-weight decode benchmark (sliding + CSA + HCA)."""

import argparse

from decode_benchmark import DecodeBenchmark, parse_backends, prefill
import small_model
import v4_loader


def make_prompt_ids(tokenizer, prompt, min_tokens):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    if min_tokens > ids.shape[1]:
        repeats = (min_tokens + ids.shape[1] - 1) // ids.shape[1]
        ids = ids.repeat(1, repeats)[:, :min_tokens]
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--min-prompt-tokens", type=int, default=0,
                        help="Repeat prompt IDs to at least this length (e.g. 256 crosses HCA windows)")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--layers", default="", help="Optional comma-separated source layer indices")
    parser.add_argument("--backends", default="eager,megakernel,attn,hc,megakernel+attn+hc")
    args = parser.parse_args()
    if args.new_tokens < 1 or args.rounds < 1 or args.min_prompt_tokens < 1 and args.min_prompt_tokens != 0:
        parser.error("--new-tokens/--rounds must be positive and --min-prompt-tokens >= 0")
    try:
        backends = parse_backends(args.backends)
    except ValueError as error:
        parser.error(str(error))
    layer_indices = tuple(int(x) for x in args.layers.split(",") if x.strip()) if args.layers else None

    model, tokenizer, _ = small_model.load_small_model(args.model_dir, layer_indices)
    benchmark = DecodeBenchmark(model, backends)
    ids = make_prompt_ids(tokenizer, args.prompt, args.min_prompt_tokens).to(benchmark.input_device)
    cache, seed, elapsed = prefill(model, ids, benchmark.synchronize)
    print(f"[small-bench] prefill {ids.shape[1]} tokens {elapsed:.3f}s first={seed.item()}", flush=True)
    benchmark.compare(cache, seed, args.new_tokens, args.rounds, "[small-bench]")
    print("SMALL_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
