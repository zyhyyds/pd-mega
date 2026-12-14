"""V4-Flash 8 卡加载 — 在已验证的分配代码后直接填权重。

Step 1/2 完全保持 verified_steps.py 已验证成功的代码不变。
Step 3 逐 shard 填充：expert 逐块 copy（每块 16MB），普通参数直接 copy。

运行:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python3 verified_steps_full.py
"""
import glob
import re
import time

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
N_GPU_LAYERS = 32

# 与 transformers conversion_mapping.py deepseek_v4 一致
RENAMES = [
    (r"^embed\.weight$", "embed_tokens.weight"),
    (r"^head\.weight$", "lm_head.weight"),
    (r"^hc_head_fn$", "hc_head.hc_fn"),
    (r"^hc_head_base$", "hc_head.hc_base"),
    (r"^hc_head_scale$", "hc_head.hc_scale"),
    (r"\.attn\.", ".self_attn."),
    (r"\.ffn\.", ".mlp."),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_attn_fn$", ".attn_hc.fn"),
    (r"\.hc_attn_base$", ".attn_hc.base"),
    (r"\.hc_attn_scale$", ".attn_hc.scale"),
    (r"\.hc_ffn_fn$", ".ffn_hc.fn"),
    (r"\.hc_ffn_base$", ".ffn_hc.base"),
    (r"\.hc_ffn_scale$", ".ffn_hc.scale"),
    (r"\.attn_sink$", ".sinks"),
    (r"\.wq_a\.", ".q_a_proj."),
    (r"\.wq_b\.", ".q_b_proj."),
    (r"\.wkv\.", ".kv_proj."),
    (r"\.wo_a\.", ".o_a_proj."),
    (r"\.wo_b\.", ".o_b_proj."),
    (r"\.q_norm\.", ".q_a_norm."),
    (r"\.norm\.", ".kv_norm."),
    (r"\.gate\.bias$", ".gate.e_score_correction_bias"),
    (r"\.shared_experts\.w1\.", ".shared_experts.gate_proj."),
    (r"\.shared_experts\.w2\.", ".shared_experts.down_proj."),
    (r"\.shared_experts\.w3\.", ".shared_experts.up_proj."),
]


def rename_key(k):
    for pat, rep in RENAMES:
        if re.search(pat, k):
            k = re.sub(pat, rep, k)
    if k.startswith(("embed_tokens", "norm", "hc_head")):
        k = "model." + k
    return k


def dequant(t, scale):
    if t.dtype == torch.float8_e4m3fn:
        out = t.float()
        if scale is not None:
            out = out * scale.float()
        return out.to(torch.bfloat16)
    return t.to(torch.bfloat16)


def get_param(model, pname):
    """按点分路径取 Parameter。"""
    parts = pname.split(".")
    if parts[0] == "model":
        obj = model.model
        parts = parts[1:]
    elif parts[0] == "lm_head":
        return model.lm_head.weight if len(parts) == 2 and parts[1] == "weight" else None
    else:
        return None
    for attr in parts:
        if not hasattr(obj, attr):
            return None
        obj = getattr(obj, attr)
    return obj if isinstance(obj, torch.nn.Parameter) else None


# ---------------- 已验证成功的代码，原样保留 ----------------
def step1_meta_model():
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    return model


def step2_allocate(model):
    for i in range(N_GPU_LAYERS):
        model.model.layers[i].to_empty(device=f"cuda:{i//4}")
    for i in range(N_GPU_LAYERS, N_LAYERS):
        model.model.layers[i].to_empty(device="cpu")
    model.model.embed_tokens.to_empty(device="cuda:0")
    model.model.norm.to_empty(device="cuda:0")
    if hasattr(model.model, "hc_head"):
        model.model.hc_head.to_empty(device="cuda:0")
    with torch.no_grad():
        model.lm_head.weight = model.model.embed_tokens.weight
# -----------------------------------------------------------


def step3_fill(model, max_layers=None):
    """逐 shard 填权重。expert 逐块 copy，避免大临时张量。"""
    shards = sorted(glob.glob(MODEL + "/*.safetensors"))
    print(f"shard 数: {len(shards)}", flush=True)
    t0 = time.time()
    filled = 0

    for fi, sf in enumerate(shards):
        with safe_open(sf, framework="pt") as f:
            keys = set(f.keys())
            layer_ids = sorted({int(m.group(1)) for k in keys
                                if (m := re.match(r"layers\.(\d+)\.", k))})
            lid = layer_ids[0] if layer_ids else -1

            if max_layers is not None and lid >= max_layers and lid >= 0:
                continue

            # --- expert 合并：逐 expert 写 GPU/CPU 目标切片 ---
            if lid >= 0:
                exp = model.model.layers[lid].mlp.experts
                for k in keys:
                    m = re.match(r"layers\.\d+\.mlp\.experts\.(\d+)\.(w[123])\.weight", k)
                    if not m:
                        continue
                    ei, wn = int(m.group(1)), m.group(2)
                    sk = k[:-7] + ".scale"
                    w = f.get_tensor(k)
                    scale = f.get_tensor(sk) if sk in keys else None
                    val = dequant(w, scale)
                    if wn in ("w1", "w3"):
                        target = exp.gate_up_proj
                        half = target.shape[1] // 2
                        col = 0 if wn == "w1" else half
                        target[ei, col:col+half, :].copy_(val.to(target.device))
                    else:  # w2
                        target = exp.down_proj
                        target[ei].copy_(val.to(target.device))
                    del w, scale, val
                if layer_ids:
                    print(f"  shard {fi+1:02d} layer{lid}: expert 完成 {time.time()-t0:.0f}s", flush=True)

            # --- 普通参数（含 shared_experts）---
            for k in keys:
                if re.match(r"layers\.\d+\.mlp\.experts\.\d+\.", k):
                    continue  # 已处理
                pname = rename_key(k)
                p = get_param(model, pname)
                if p is None:
                    continue
                if pname.endswith(".scale"):
                    continue
                t = f.get_tensor(k)
                sk = k.replace(".weight", ".scale")
                scale = f.get_tensor(sk) if sk in keys else None
                val = dequant(t, scale)
                if val.shape == p.shape:
                    with torch.no_grad():
                        p.copy_(val.to(p.device))
                    filled += 1
                else:
                    print(f"  SHAPE SKIP {k} -> {pname}: {val.shape} vs {p.shape}", flush=True)
                del t, scale, val

        if fi % 8 == 0:
            print(f"  shard {fi+1}/{len(shards)} filled={filled} {time.time()-t0:.0f}s", flush=True)

    print(f"填充完成 {time.time()-t0:.1f}s, 普通参数 {filled} 个", flush=True)


def main():
    print("Step 1: meta 模型构造...", flush=True)
    model = step1_meta_model()
    print("Step 2: 8 卡分配...", flush=True)
    step2_allocate(model)
    for i in [0, 1, 7]:
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: free={f/1024**3:.1f} used={torch.cuda.memory_allocated(i)/1024**3:.1f}", flush=True)
    print("分配成功，开始填权重", flush=True)
    import os
    if os.environ.get("ALLOC_ONLY"):
        print("ALLOC_ONLY: 退出", flush=True)
        return

    # 先只填 2 层验证流程（快速）
    step3_fill(model, max_layers=2)

    print("\n前 2 层填充成功", flush=True)
    for i in [0, 1, 7]:
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: free={f/1024**3:.1f} used={torch.cuda.memory_allocated(i)/1024**3:.1f}", flush=True)


if __name__ == "__main__":
    main()
