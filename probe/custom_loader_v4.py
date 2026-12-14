"""V4-Flash 自定义加载器：逐 shard 读取 + GPU 端直接 copy_，绕开 transformers 双缓冲。

核心：
- meta device 构造模型骨架（18s，不占内存）
- 预先在目标 GPU 上 empty 出每个参数张量
- 从 safetensors 逐 tensor 读取，FP8 反量化后直接 copy_ 到 GPU 对应切片
- 同一时刻只持有一个专家的临时张量（~16 MB），峰值显存 = 权重本身

用法:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 custom_loader_v4.py [--layer-test 0]
"""
import argparse
import glob
import json
import os
import re
import time

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
BUCKETS = [4, 4, 4, 4, 4, 4, 4, 4]  # 32 层上 GPU, 后 11 层 CPU offload


def build_device_map():
    dm = {}
    idx = 0
    for gpu, sz in enumerate(BUCKETS):
        for _ in range(sz):
            dm[f"model.layers.{idx}"] = gpu
            idx += 1
    # 剩余层 offload 到 CPU
    for i in range(idx, N_LAYERS):
        dm[f"model.layers.{i}"] = "cpu"
    for k in ["model.embed_tokens", "lm_head", "model.norm", "model.hc_head"]:
        dm[k] = 0
    return dm


def gpu_for_param(name, dm):
    """按参数名前缀找目标设备（int=GPU, 'cpu'=CPU offload）。"""
    if name in dm:
        return dm[name]
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        prefix = ".".join(parts[:i])
        if prefix in dm:
            return dm[prefix]
    raise KeyError(f"no device for {name}")


# --- 权重 key 重命名（来自 transformers conversion_mapping.py deepseek_v4）---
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
    # expert 权重特殊处理: ffn.experts.N.wX -> mlp.experts (合并)
    m = re.match(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(w[123])\.(weight|scale)", k)
    if m:
        return ("expert", int(m.group(1)), int(m.group(2)), m.group(3), m.group(4))
    # 顶层 key 加 model. 前缀
    if k.startswith(("embed_tokens", "norm", "hc_head")):
        k = "model." + k
    return ("param", k)


def dequant(t, scale=None):
    """FP8/BF16 -> BF16。scale shape [rows,1] per-channel。"""
    if t.dtype == torch.float8_e4m3fn:
        out = t.float()
        if scale is not None:
            out = out * scale.float()
        return out.to(torch.bfloat16)
    return t.to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer-test", type=int, default=-1,
                    help="只加载指定层到 GPU0 做验证")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--new-tokens", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    params = dict(model.named_parameters())
    print(f"meta 模型: {len(params)} 参数, {time.time()-t0:.1f}s", flush=True)

    dm = build_device_map()
    print("device_map:", {f"GPU{i}": f"layers {i*5}-{i*5+4}" for i in range(8)})

    # 预分配：逐层 module.to_empty（避免逐参数 id 映射冲突）
    print("\n=== 预分配 GPU 参数（逐层 to_empty）===", flush=True)
    t1 = time.time()
    for idx in range(N_LAYERS):
        dev = dm.get(f"model.layers.{idx}", "cpu")
        target = f"cuda:{dev}" if isinstance(dev, int) else "cpu"
        model.model.layers[idx].to_empty(device=target)
    model.model.embed_tokens.to_empty(device="cuda:0")
    model.model.norm.to_empty(device="cuda:0")
    if hasattr(model.model, "hc_head"):
        model.model.hc_head.to_empty(device="cuda:0")
    # lm_head 与 embed_tokens tied，复用同一张量
    with torch.no_grad():
        model.lm_head.weight = model.model.embed_tokens.weight

    params = dict(model.named_parameters())
    print(f"预分配完成 {time.time()-t1:.1f}s; 参数 device 样例: {next(iter(params.values())).device}", flush=True)

    # 逐 shard 加载
    print("\n=== 逐 shard 加载 ===", flush=True)
    t2 = time.time()
    shard_files = sorted(glob.glob(MODEL + "/*.safetensors"))
    loaded = 0
    skipped = 0
    for fi, sf in enumerate(shard_files):
        with safe_open(sf, framework="pt") as f:
            keys = list(f.keys())
            # 一次性找出本 shard 的层号（每层一个 shard）
            layer_ids = set()
            for k in keys:
                m = re.match(r"layers\.(\d+)\.", k)
                if m:
                    layer_ids.add(int(m.group(1)))
            layer_id = sorted(layer_ids)[0] if layer_ids else -1

            # --- expert 权重合并：逐 expert 直接写入 GPU 目标切片 ---
            if layer_id >= 0:
                exp_keys = [k for k in keys if re.match(r"layers\.\d+\.mlp\.experts\.\d+\.", k)]
                for pname, wnames in [
                    (f"model.layers.{layer_id}.mlp.experts.gate_up_proj", ("w1", "w3")),
                    (f"model.layers.{layer_id}.mlp.experts.down_proj", ("w2",)),
                ]:
                    if pname not in params:
                        continue
                    target = params[pname]  # 已在 GPU 上预分配
                    for k in exp_keys:
                        m = re.match(r"layers\.\d+\.mlp\.experts\.(\d+)\.(\w+)\.(weight|scale)", k)
                        if not m or m.group(2) not in wnames or m.group(3) != "weight":
                            continue
                        ei = int(m.group(1))
                        if ei >= target.shape[0]:
                            continue
                        w = f.get_tensor(k)
                        sk = k[:-7] + ".scale"  # 去 ".weight" 加 ".scale"
                        scale = f.get_tensor(sk) if sk in keys else None
                        val = dequant(w, scale).to(target.device)
                        if len(wnames) == 2:
                            # gate_up: w1 -> 前半, w3 -> 后半
                            half = target.shape[1] // 2
                            col = 0 if m.group(2) == "w1" else half
                            target[ei, col:col+half, :].copy_(val)
                        else:
                            target[ei].copy_(val)
                        del w, val
                    loaded += 1

            for k in keys:
                parsed = rename_key(k)
                if parsed[0] != "param":
                    skipped += 1
                    continue
                pname = parsed[1]
                if pname not in params:
                    skipped += 1
                    continue
                p = params[pname]
                if pname.endswith(".scale"):
                    skipped += 1
                    continue
                # expert 权重已单独处理
                if ".experts." in pname and "shared_experts" not in pname:
                    skipped += 1
                    continue
                t = f.get_tensor(k)
                sk = k.replace(".weight", ".scale")
                scale = f.get_tensor(sk) if sk in keys else None
                val = dequant(t, scale)
                if val.shape != p.shape:
                    print(f"  SHAPE MISMATCH {k} -> {pname}: {val.shape} vs {p.shape}", flush=True)
                    skipped += 1
                    continue
                with torch.no_grad():
                    p.copy_(val.to(p.device))
                del t, val
                loaded += 1
        if fi % 5 == 0:
            print(f"  shard {fi+1}/{len(shard_files)} layer={layer_id} loaded={loaded} skipped={skipped} {(time.time()-t2):.0f}s", flush=True)
    print(f"加载完成 {time.time()-t2:.1f}s loaded={loaded} skipped={skipped}")

    print("\n=== 显存 ===")
    nvis = torch.cuda.device_count()
    for i in range(nvis):
        fr, tt = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: used={(tt-fr)/1024**3:.1f} GiB")

    if args.layer_test >= 0:
        print("\n单层验证模式，跳过多卡生成")
        return

    # 生成
    tok = None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model.eval()
    ids = tok(args.prompt, return_tensors="pt").input_ids.to("cuda:0")
    print(f"\n=== 生成 prompt={ids.shape[1]} tokens ===", flush=True)
    t3 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.new_tokens, do_sample=False)
    dt = time.time() - t3
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"OUTPUT: {text[:400]!r}")
    print(f"耗时 {dt:.1f}s, {args.new_tokens/dt:.2f} tok/s")
    result = {"load_s": time.time()-t0, "generate_s": dt,
              "tok_per_s": args.new_tokens/dt, "output": text}
    with open("/tmp/v4_custom_result.json", "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
