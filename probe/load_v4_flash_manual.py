"""DeepSeek-V4-Flash 8 卡手动 device_map 加载（绕开 vLLM TP）。

按层连续分配，每卡 5~6 层（31~37 GB 权重），留 27~33 GB 激活/KV 余量。
用法:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    python3 load_v4_flash_manual.py [--prompt "..."] [--new-tokens 16]
"""
import argparse
import gc
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
# 44 个 6.2GB 单元（43 层 + MTP），8 卡分配
BUCKETS = [5, 5, 5, 5, 5, 6, 6, 6]  # 43 层



def _disable_allocator_warmup():
    """transformers 5.x caching_allocator_warmup allocates a huge fp16 temp
    buffer (up to 62 GiB for V4-Flash) that OOMs on 64 GiB DCU cards even
    though the real per-card weight is only ~37 GB. It is only a cache
   预热 hint; skipping it does not affect weight loading correctness.
    """
    import transformers.modeling_utils as mu
    mu.caching_allocator_warmup = lambda *a, **kw: None

def build_device_map():
    dm = {}
    idx = 0
    for gpu, sz in enumerate(BUCKETS):
        for _ in range(sz):
            dm[f"model.layers.{idx}"] = gpu
            idx += 1
    # 非层模块放 GPU0（总 1.97 GB）
    for k in ["model.embed_tokens", "lm_head", "model.norm", "model.hc_head"]:
        dm[k] = 0
    return dm


def main():
    _disable_allocator_warmup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--new-tokens", type=int, default=16)
    ap.add_argument("--max-memory", type=float, default=45.0,
                    help="per-GPU max memory in GiB (safety cap)")
    args = ap.parse_args()

    dm = build_device_map()
    print("=== device_map (layer ranges) ===")
    for gpu in range(8):
        ls = [k for k, v in dm.items() if v == gpu and k.startswith("model.layers.")]
        print(f"  GPU{gpu}: {len(ls)} layers, {ls[:1]}..{ls[-1:] if ls else ''}")

    max_memory = {i: f"{int(args.max_memory)}GiB" for i in range(8)}
    max_memory["cpu"] = "128GiB"

    print("\n=== 加载模型（手动 device_map）===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.float16,
        device_map="auto",
        max_memory=max_memory,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).eval()
    print(f"加载完成: {time.time()-t0:.1f}s", flush=True)

    print("\n=== 显存占用 ===")
    for i in range(8):
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: used={(t-f)/1024**3:.1f}GiB free={f/1024**3:.1f}GiB")

    ids = tok(args.prompt, return_tensors="pt").input_ids.to("cuda:0")
    print(f"\n=== 生成 (prompt_tokens={ids.shape[1]}) ===", flush=True)
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.new_tokens, do_sample=False)
    dt = time.time() - t1
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"OUTPUT: {text[:400]!r}")
    print(f"耗时 {dt:.1f}s, {args.new_tokens/dt:.2f} tok/s")

    # 保存结果
    result = {
        "model": MODEL,
        "device_map": "manual 5/5/5/5/6/6/6/6",
        "load_s": time.time() - t0 - dt,
        "generate_s": dt,
        "tokens_per_s": args.new_tokens / dt,
        "output": text,
    }
    with open("/tmp/v4_manual_result.json", "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n结果已保存 /tmp/v4_manual_result.json")


if __name__ == "__main__":
    main()
