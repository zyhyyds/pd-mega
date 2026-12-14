"""V4-Flash FP8 不反量化加载（8 卡，transformers use_optimized_inference + Triton GEMM）。

关键：
- use_optimized_inference=True → 权重保持 FP8 (274GB)，不反量化成 BF16 (529GB)
- patch _scaled_mm_rowwise → Triton FP8 GEMM（DCU gfx936 可用）
- device_map 分片到 8 卡，每卡约 34GB

运行:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 load_v4_fp8.py
"""
import os
import time

import torch

# === Patch 1: transformers FP8 GEMM -> Triton (DCU 可用) ===
import transformers.integrations.compressed_tensors as _ct
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    triton_scaled_mm as _triton_mm,
)


def _fp8_mm(input, weight, scale_a, scale_b, out_dtype, bias=None):
    # weight: [K,N] FP8; scale_a: [M,1] or [M]; scale_b: [1,N] -> [N,1]
    if scale_a.dim() == 1:
        scale_a = scale_a.unsqueeze(-1)
    if scale_b.dim() == 2 and scale_b.shape[0] == 1:
        scale_b = scale_b.t()
    return _triton_mm(input, weight, scale_a.contiguous(),
                      scale_b.contiguous(), out_dtype, bias)


_ct._scaled_mm_rowwise = _fp8_mm
print("[patch] _scaled_mm_rowwise -> triton_scaled_mm", flush=True)

# Patch 2: 跳过 62GiB fp16 预热 buffer（DCU 64GB 卡上必 OOM，仅缓存预热，安全）
import transformers.modeling_utils as _mu
_mu.caching_allocator_warmup = lambda *a, **kw: None
print("[patch] caching_allocator_warmup -> no-op", flush=True)

# Patch 3: materialize 并发 4->1，避免多个大 tensor 同时 copy 造成双缓冲 OOM
import transformers.core_model_loading as _cml
_cml.GLOBAL_WORKERS = 1
print("[patch] GLOBAL_WORKERS 4 -> 1", flush=True)

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"


def main():
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    import json
    with open(os.path.join(MODEL, "config.json")) as f:
        raw = json.load(f)
    qdict = dict(raw["compression_config"])
    qdict["use_optimized_inference"] = True
    qdict["dequantize"] = False
    qdict["quantization_status"] = "compressed"
    cfg.quantization_config = qdict
    print(f"use_optimized_inference=True (dict mode)", flush=True)

    max_memory = {i: "60GiB" for i in range(8)}
    max_memory["cpu"] = "256GiB"

    print("加载模型（FP8，不反量化）...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        config=cfg,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).eval()
    print(f"加载完成 {time.time()-t0:.1f}s", flush=True)

    # 检查权重 dtype
    named = dict(model.named_parameters())
    fp8 = sum(1 for p in named.values() if p.dtype == torch.float8_e4m3fn)
    bf16 = sum(1 for p in named.values() if p.dtype == torch.bfloat16)
    print(f"参数 dtype: fp8={fp8} bf16={bf16} total={len(named)}")

    for i in range(8):
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: used={(t-f)/1024**3:.1f} free={f/1024**3:.1f}")

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
    print(f"生成 prompt={ids.shape[1]}...", flush=True)
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=8, do_sample=False)
    print(f"OUTPUT: {tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)[:300]!r}")
    print(f"生成 {time.time()-t1:.1f}s")


if __name__ == "__main__":
    main()
