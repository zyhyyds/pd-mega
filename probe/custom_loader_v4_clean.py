"""V4-Flash 自定义加载器（验证版）：严格按独立测试成功的流程组织。

已验证步骤：
1. meta 模型构造 18s ✓
2. 8 卡各 4 层 to_empty（每卡 49.1 GB，余 14.4 GB）✓
3. 11 层 CPU offload ✓
4. 单层权重加载 + expert 合并 ✓

用法:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 custom_loader_v4_clean.py
"""
import glob
import json
import re
import time

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
N_GPU_LAYERS = 32  # 8 卡 × 4 层
CFG = None

RENAMES = [
    (r"^embed\.weight$", "embed_tokens.weight"),
    (r"^head\.weight$", "lm_head.weight"),
    (r"^hc_head_fn$", "hc_head.hc_fn"),
    (r"^hc_head_base$", "hc_head.hc_base"),
    (r"^hc_head_scale$", "hc_head.hc_scale"),
    (r"\.attn\.", ".self_attn."), (r"\.ffn\.", ".mlp."),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_attn_fn$", ".attn_hc.fn"), (r"\.hc_attn_base$", ".attn_hc.base"),
    (r"\.hc_attn_scale$", ".attn_hc.scale"),
    (r"\.hc_ffn_fn$", ".ffn_hc.fn"), (r"\.hc_ffn_base$", ".ffn_hc.base"),
    (r"\.hc_ffn_scale$", ".ffn_hc.scale"),
    (r"\.attn_sink$", ".sinks"),
    (r"\.wq_a\.", ".q_a_proj."), (r"\.wq_b\.", ".q_b_proj."),
    (r"\.wkv\.", ".kv_proj."), (r"\.wo_a\.", ".o_a_proj."),
    (r"\.wo_b\.", ".o_b_proj."), (r"\.q_norm\.", ".q_a_norm."),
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
    m = re.match(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(w[123])\.(weight|scale)", k)
    if m:
        return None  # expert 权重单独处理
    if k.startswith(("embed_tokens", "norm", "hc_head")):
        k = "model." + k
    return k


def dequant(t, scale=None):
    if t.dtype == torch.float8_e4m3fn:
        out = t.float()
        if scale is not None:
            out = out * scale.float()
        return out.to(torch.bfloat16)
    return t.to(torch.bfloat16)


def main():
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    print(f"meta 模型构造 {time.time()-t0:.1f}s", flush=True)

    # 严格按独立测试验证成功的流程
    _f, _t = torch.cuda.mem_get_info(0)
    print(f"to_empty 前 GPU0 free={_f/1024**3:.1f} GiB", flush=True)
    for i in range(N_GPU_LAYERS):
        model.model.layers[i].to_empty(device=f"cuda:{i//4}")
    print(f"{N_GPU_LAYERS} 层 GPU 分配完成", flush=True)
    for i in range(N_GPU_LAYERS, N_LAYERS):
        model.model.layers[i].to_empty(device="cpu")
    print(f"{N_LAYERS-N_GPU_LAYERS} 层 CPU offload 完成", flush=True)
    model.model.embed_tokens.to_empty(device="cuda:0")
    model.model.norm.to_empty(device="cuda:0")
    if hasattr(model.model, "hc_head"):
        model.model.hc_head.to_empty(device="cuda:0")
    with torch.no_grad():
        model.lm_head.weight = model.model.embed_tokens.weight
    print(f"全部 to_empty 完成 {time.time()-t0:.1f}s", flush=True)

    for i in [0, 1, 7]:
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: free={f/1024**3:.1f} used={torch.cuda.memory_allocated(i)/1024**3:.1f}", flush=True)

    # 逐 shard 加载（单层验证通过的逻辑）
    print("\n逐 shard 加载...", flush=True)
    t2 = time.time()
    shards = sorted(glob.glob(MODEL + "/*.safetensors"))
    loaded = 0
    for fi, sf in enumerate(shards):
        with safe_open(sf, framework="pt") as f:
            keys = list(f.keys())
            layer_ids = {int(m.group(1)) for k in keys if (m := re.match(r"layers\.(\d+)\.", k))}
            lid = sorted(layer_ids)[0] if layer_ids else -1

            # expert 合并
            if lid >= 0:
                exp_keys = [k for k in keys if re.match(r"layers\.\d+\.mlp\.experts\.\d+\.", k)]
                for pname, wnames in [
                    (f"model.layers.{lid}.mlp.experts.gate_up_proj", ("w1", "w3")),
                    (f"model.layers.{lid}.mlp.experts.down_proj", ("w2",)),
                ]:
                    # 从模型获取参数
                    if lid < N_GPU_LAYERS:
                        dev = f"cuda:{lid//4}"
                    else:
                        dev = "cpu"
                    mod = model.model.layers[lid].mlp.experts
                    target = mod.gate_up_proj if "gate_up" in pname else mod.down_proj
                    for k in exp_keys:
                        m = re.match(r"layers\.\d+\.mlp\.experts\.(\d+)\.(\w+)\.(weight|scale)", k)
                        if not m or m.group(2) not in wnames or m.group(3) != "weight":
                            continue
                        ei = int(m.group(1))
                        if ei >= target.shape[0]:
                            continue
                        w = f.get_tensor(k)
                        sk = k[:-7] + ".scale"
                        scale = f.get_tensor(sk) if sk in keys else None
                        val = dequant(w, scale).to(target.device)
                        if len(wnames) == 2:
                            half = target.shape[1] // 2
                            col = 0 if m.group(2) == "w1" else half
                            target[ei, col:col+half, :].copy_(val)
                        else:
                            target[ei].copy_(val)
                        del w, val
                    loaded += 1

            # 普通参数
            for k in keys:
                pname = rename_key(k)
                if pname is None:
                    continue
                # 获取参数对象
                if pname.startswith("model.layers."):
                    parts = pname.split(".")
                    li = int(parts[2])
                    obj = model.model.layers[li]
                    for attr in parts[3:]:
                        if not hasattr(obj, attr):
                            obj = None
                            break
                        obj = getattr(obj, attr)
                    if obj is None:
                        continue
                    p = obj if isinstance(obj, torch.nn.Parameter) else None
                elif pname == "embed_tokens.weight":
                    p = model.model.embed_tokens.weight
                elif pname == "lm_head.weight":
                    p = model.lm_head.weight
                elif pname == "norm.weight":
                    p = model.model.norm.weight
                elif pname.startswith("hc_head."):
                    obj = model.model.hc_head
                    for attr in pname.split(".")[1:]:
                        if not hasattr(obj, attr):
                            obj = None
                            break
                        obj = getattr(obj, attr)
                    p = obj if isinstance(obj, torch.nn.Parameter) else None
                else:
                    p = None
                if p is None or not isinstance(p, torch.nn.Parameter):
                    continue
                if pname.endswith(".scale"):
                    continue
                t = f.get_tensor(k)
                sk = k.replace(".weight", ".scale")
                scale = f.get_tensor(sk) if sk in keys else None
                val = dequant(t, scale)
                if val.shape != p.shape:
                    continue
                with torch.no_grad():
                    p.copy_(val.to(p.device))
                del t, val
                loaded += 1
        if fi % 8 == 0:
            print(f"  shard {fi+1}/{len(shards)} loaded={loaded} {time.time()-t2:.0f}s", flush=True)
    print(f"加载完成 {time.time()-t2:.1f}s loaded={loaded}", flush=True)

    # 生成
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model.eval()
    ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
    print(f"生成中... prompt={ids.shape[1]}", flush=True)
    t3 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=8, do_sample=False)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"OUTPUT: {text[:300]!r}")
    print(f"生成 {time.time()-t3:.1f}s")


if __name__ == "__main__":
    main()
