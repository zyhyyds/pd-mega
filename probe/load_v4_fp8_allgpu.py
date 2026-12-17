"""Load V4-Flash on the visible DCUs and run a greedy generation smoke test."""

import argparse

import torch

from decode_benchmark import DecodeBenchmark
import v4_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--new-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.new_tokens < 1:
        parser.error("--new-tokens must be positive")

    model, tokenizer, _ = v4_loader.load_inference(args.model_dir)
    benchmark = DecodeBenchmark(model, {"eager": frozenset()})
    for device in benchmark.devices:
        free, total = torch.cuda.mem_get_info(device)
        print(f"  {device}: used={(total-free)/1024**3:.1f}GB free={free/1024**3:.1f}", flush=True)

    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(benchmark.input_device)
    print(f"prompt={ids.shape[1]}", flush=True)
    result, elapsed = benchmark.time_call(model.generate, ids, max_new_tokens=args.new_tokens, do_sample=False)
    tokens = result[0, ids.shape[1]:].tolist()
    print(f"OUTPUT: {tokenizer.decode(tokens, skip_special_tokens=True)[:300]!r}", flush=True)
    print(f"RAW: {tokenizer.decode(tokens)[:300]!r}", flush=True)
    print(f"TOKEN_IDS: {tokens}", flush=True)
    print(f"生成 {elapsed:.1f}s", flush=True)
    print("ALL SUCCESS", flush=True)


if __name__ == "__main__":
    main()
