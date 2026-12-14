"""MoE 模型 KV cache 复测（E1）。

验证三件事：
1. KV cache 张量非零，且增量 decode 后序列长度正确增长；
2. 数值正确性：WITH cache 的 logits 与全量重算（NO cache）的 logits 一致；
3. 延迟：WITH cache vs NO cache 的 decode 步长对比。

用法:
  HIP_VISIBLE_DEVICES=0 python3 test_moe_kv_cache.py --model /path --tag NAME
"""
import argparse
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def cache_layers(pkv):
    """兼容 transformers 5.x DynamicCache。"""
    if hasattr(pkv, "layers"):
        return list(pkv.layers)
    return None


def describe(tag, pkv, max_layers=4):
    layers = cache_layers(pkv)
    if layers is None:
        print(f"[{tag}] 未知 cache 类型: {type(pkv).__name__}")
        return None
    print(f"[{tag}] 层数={len(layers)}")
    for i, l in enumerate(layers[:max_layers]):
        k, v = l.keys, l.values
        kmax = k.abs().max().item()
        vmax = v.abs().max().item()
        print(f"  layer{i}: keys={tuple(k.shape)} k_absmax={kmax:.6g} "
              f"v_absmax={vmax:.6g} 全零={kmax == 0.0}")
    return layers


def logits_diff(pkv, tok, prompt_ids, next_token, model):
    """WITH cache 一步 vs 全量重算一步的 logits 差异。"""
    dev = next_token.device
    with torch.no_grad():
        out_c = model(input_ids=next_token, past_key_values=pkv,
                      use_cache=True)
        full = torch.cat([prompt_ids, next_token], dim=1)
        out_n = model(input_ids=full, use_cache=False)
    a = out_c.logits[0, -1, :].float()
    b = out_n.logits[0, -1, :].float()
    d = (a - b).abs()
    top = torch.topk(b, 5).indices.tolist()
    print(f"  WITH vs NO logits: max_abs_diff={d.max().item():.6g} "
          f"mean_abs_diff={d.mean().item():.6g} "
          f"argmax_same={bool(a.argmax().item() == b.argmax().item())}")
    print(f"  top5 tokens: {[(tok.decode([t]), round(b[t].item(), 3)) for t in top]}")
    return d.max().item()


def bench_decode(model, tok, prompt_ids, steps=8, warmup=2):
    """分别计时 WITH cache 与 NO cache 的逐步 decode。"""
    dev = prompt_ids.device

    def run(with_cache):
        times = []
        pkv = None
        cur = prompt_ids
        nxt = prompt_ids[:, -1:]
        for s in range(steps + warmup):
            inp = nxt if with_cache else torch.cat([prompt_ids, nxt], dim=1)
            if with_cache:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(input_ids=inp, past_key_values=pkv, use_cache=True)
                torch.cuda.synchronize()
                pkv = out.past_key_values
            else:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(input_ids=inp, use_cache=False)
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000
            if s >= warmup:
                times.append(dt)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
        return times

    tw = run(True)
    tn = run(False)
    print(f"\n=== decode 延迟 (steps={steps}, warmup={warmup}) ===")
    print(f"  WITH cache: mean={statistics.mean(tw):.2f} ms  "
          f"p50={statistics.median(tw):.2f} ms  samples={[round(x,1) for x in tw]}")
    print(f"  NO   cache: mean={statistics.mean(tn):.2f} ms  "
          f"p50={statistics.median(tn):.2f} ms  samples={[round(x,1) for x in tn]}")
    gain = (statistics.mean(tn) - statistics.mean(tw)) / statistics.mean(tn) * 100
    print(f"  WITH 相对 NO: {gain:+.1f}% (正值=加速)")
    return gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--prompt-tokens", type=int, default=24)
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()

    print(f"=== {args.tag} ===", flush=True)
    print(f"model: {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0").eval()
    print(f"模型加载完成: {next(model.parameters()).dtype}", flush=True)

    prompt = "The capital of France is Paris. The capital of Germany is Berlin. " * 3
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    ids = ids[:, :args.prompt_tokens]
    print(f"prompt tokens: {ids.shape[1]}", flush=True)

    # ---- prefill ----
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    pkv = out.past_key_values
    layers = describe("prefill", pkv)
    if layers is not None:
        l0 = layers[0]
        print(f"  prefill cache 长度: {l0.keys.shape[2]}")

    # ---- 数值正确性 ----
    print("\n=== 数值正确性 (WITH vs NO cache) ===", flush=True)
    nxt = out.logits[:, -1:, :].argmax(dim=-1)
    d = logits_diff(pkv, tok, ids, nxt, model)

    # ---- 增量增长 ----
    with torch.no_grad():
        out2 = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
    l2 = cache_layers(out2.past_key_values)
    if l2 is not None:
        print(f"\n=== 增量后 cache 长度: {l2[0].keys.shape[2]} "
              f"(prefill {layers[0].keys.shape[2]}) ===")

    # ---- 延迟 ----
    gain = bench_decode(model, tok, ids, steps=args.steps)

    print("\n=== 汇总 ===")
    print(json.dumps({
        "model": args.tag,
        "layers": len(layers) if layers else None,
        "cache_nonzero": bool(layers[0].keys.abs().max().item() > 0) if layers else None,
        "logits_max_abs_diff": d,
        "decode_speedup_pct": gain,
    }))


if __name__ == "__main__":
    main()
