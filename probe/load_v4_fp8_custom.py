"""V4-Flash 8 卡部署 — FP8 不反量化 + Expert 按需反量化。

核心策略：
- Attention/Linear 层：CompressedTensorsFP8Linear + Triton FP8 GEMM（已验证）
- Expert（占 90% 权重）：FP8 存储（274GB），forward 时按需反量化当前 expert（6个/token）
- 逐 shard meta 加载，绕开 transformers materialize 双缓冲

显存：274 GB 权重分 8 卡，每卡 ~34 GB，43 层全上 GPU，无 offload。

运行:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 load_v4_fp8_custom.py
"""
import glob
import json
import re
import time

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.compressed_tensors import (
    replace_with_compressed_tensors_fp8_linear,
)
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    triton_scaled_mm,
)

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
FP8 = torch.float8_e4m3fn

# ---------- Patch 1: Linear 层 FP8 GEMM 走 Triton ----------
import transformers.integrations.compressed_tensors as _ct


def _fp8_mm(input, weight, scale_a, scale_b, out_dtype, bias=None):
    if scale_a.dim() == 1:
        scale_a = scale_a.unsqueeze(-1)
    if scale_b.dim() == 2 and scale_b.shape[0] == 1:
        scale_b = scale_b.t()
    return triton_scaled_mm(input, weight, scale_a.contiguous(),
                            scale_b.contiguous(), out_dtype, bias)


_ct._scaled_mm_rowwise = _fp8_mm
print("[patch] Linear FP8 GEMM -> triton", flush=True)

# ---------- Patch 2: Expert 按需反量化 ----------
_orig_experts_forward = DeepseekV4Experts.forward


def _experts_forward_fp8(self, hidden_states, top_k_index, top_k_weights):
    """逐 expert 反量化 FP8 -> BF16 后计算（每次只用 6 个 expert）。"""
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(mask[expert_idx])
        # FP8 -> BF16 反量化（单个 expert 8MB，开销小）
        gu = self.gate_up_proj[expert_idx]
        gu_s = self.gate_up_scale[expert_idx]
        if gu.dtype == FP8:
            gu = gu.float() * gu_s.float()
        else:
            gu = gu.to(hidden_states.dtype)
        dn = self.down_proj[expert_idx]
        dn_s = self.down_scale[expert_idx]
        if dn.dtype == FP8:
            dn = dn.float() * dn_s.float()
        else:
            dn = dn.to(hidden_states.dtype)
        current = self._apply_gate(
            F.linear(hidden_states[token_idx].to(gu.dtype), gu.to(hidden_states.dtype))
        )
        current = F.linear(current, dn.to(hidden_states.dtype)) * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, current.to(final.dtype))
    return final


DeepseekV4Experts.forward = _experts_forward_fp8
print("[patch] Expert forward -> on-demand dequant", flush=True)


def build_model():
    """构造模型：meta 骨架 + FP8 Linear 替换 + expert 参数改 FP8。"""
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with open(f"{MODEL}/config.json") as f:
        raw = json.load(f)
    qdict = dict(raw["compression_config"])
    qdict["use_optimized_inference"] = True
    qdict["dequantize"] = False
    qdict["quantization_status"] = "compressed"
    cfg.quantization_config = qdict

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    # 替换 Linear 为 FP8 Linear
    import os
    if not os.environ.get("SKIP_FP8_LINEAR"):
        replace_with_compressed_tensors_fp8_linear(
            model, targets=["Linear"], ignore=["re:.*attn.wo_a.*"],
            modules_to_not_convert=[],
        )
    print(f"meta 模型 + FP8 Linear 替换 {time.time()-t0:.1f}s", flush=True)

    # expert 参数改为 FP8 + scale（meta 上直接改 dtype/shape）
    for layer in model.model.layers:
        e = layer.mlp.experts
        old_gu, old_dn = e.gate_up_proj, e.down_proj
        e.gate_up_proj = torch.nn.Parameter(
            torch.empty(old_gu.shape, dtype=FP8, device="meta"))
        e.down_proj = torch.nn.Parameter(
            torch.empty(old_dn.shape, dtype=FP8, device="meta"))
        e.gate_up_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, old_gu.shape[1], 1), dtype=torch.float32, device="meta"))
        e.down_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, old_dn.shape[1], 1), dtype=torch.float32, device="meta"))
    # 诊断：单层参数量
    l0 = model.model.layers[0]
    total = sum(p.numel()*p.element_size() for p in l0.parameters())
    print(f"expert 参数改为 FP8 + scale; layer0={total/1024**3:.2f}GB", flush=True)
    for n,p in list(l0.mlp.experts.named_parameters())[:4]:
        print(f"  {n}: {tuple(p.shape)} {p.device} {p.dtype}", flush=True)
    return model


def allocate(model):
    """逐层 to_empty 到 8 卡（FP8 每层 ~6GB，可全放）。"""
    import time as _t
    for i in range(32):  # 4 层/卡
        torch.cuda.empty_cache()
        _t.sleep(0.3)
        model.model.layers[i].to_empty(device=f"cuda:{i//4}")
        if i % 4 == 3:
            torch.cuda.synchronize(i//4)
            _t.sleep(0.5)
    for i in range(32, N_LAYERS):
        model.model.layers[i].to_empty(device="cpu")
    model.model.embed_tokens.to_empty(device="cuda:0")
    model.model.norm.to_empty(device="cuda:0")
    if hasattr(model.model, "hc_head"):
        model.model.hc_head.to_empty(device="cuda:0")
    with torch.no_grad():
        model.lm_head.weight = model.model.embed_tokens.weight
    print("8 卡分配完成", flush=True)


def fill_weights(model):
    """逐 shard 填充 FP8 权重（含 expert 合并，全部 FP8，不反量化）。"""
    shards = sorted(glob.glob(f"{MODEL}/*.safetensors"))
    print(f"shards={len(shards)}", flush=True)
    t0 = time.time()

    # key 重命名（attention Linear 部分）
    RENAMES = [
        (r"^embed\.weight$", "embed_tokens.weight"),
        (r"^head\.weight$", "lm_head.weight"),
        (r"^hc_head_fn$", "hc_head.hc_fn"),
        (r"^hc_head_base$", "hc_head.hc_base"),
        (r"^hc_head_scale$", "hc_head.hc_scale"),
        (r"\.attn\.", ".self_attn."),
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

    def get_param(model, pname):
        parts = pname.split(".")
        if parts[0] == "model":
            obj, parts = model.model, parts[1:]
        elif parts[0] == "lm_head":
            return model.lm_head.weight if parts[-1] == "weight" else None
        else:
            return None
        for attr in parts:
            if not hasattr(obj, attr):
                return None
            obj = getattr(obj, attr)
        return obj if isinstance(obj, torch.nn.Parameter) else None

    filled = 0
    for fi, sf in enumerate(shards):
        with safe_open(sf, framework="pt") as f:
            keys = set(f.keys())
            lid_set = sorted({int(m.group(1)) for k in keys if (m := re.match(r"layers\.(\d+)\.", k))})
            lid = lid_set[0] if lid_set else -1

            if lid >= 0:
                layer = model.model.layers[lid]
                exp = layer.mlp.experts
                # expert: w1/w3 -> gate_up_proj (FP8 + scale), w2 -> down_proj
                for k in keys:
                    m = re.match(r"layers\.\d+\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)", k)
                    if not m:
                        continue
                    ei, wn, kind = int(m.group(1)), m.group(2), m.group(3)
                    if ei >= exp.num_experts:
                        continue
                    t = f.get_tensor(k)
                    if kind == "scale":
                        sv = t.to(torch.float32).reshape(-1)
                        if wn == "w2":
                            exp.down_scale[ei, :sv.numel(), 0].copy_(sv)
                        else:  # w1 -> 前半, w3 -> 后半
                            half = exp.gate_up_scale.shape[1] // 2
                            col = 0 if wn == "w1" else half
                            exp.gate_up_scale[ei, col:col+sv.numel(), 0].copy_(sv)
                        continue
                    # FP8 weight copy（不反量化）
                    if wn in ("w1", "w3"):
                        half = exp.gate_up_proj.shape[1] // 2
                        col = 0 if wn == "w1" else half
                        exp.gate_up_proj[ei, col:col+half, :].copy_(t.to(exp.gate_up_proj.device))
                    else:
                        exp.down_proj[ei].copy_(t.to(exp.down_proj.device))
                    del t
                if lid_set:
                    print(f"  shard {fi+1:02d} layer{lid} expert done {time.time()-t0:.0f}s", flush=True)

            # 普通参数（含 shared_experts）
            for k in keys:
                if re.match(r"layers\.\d+\.ffn\.experts\.\d+\.", k):
                    continue
                pname = k
                for pat, rep in RENAMES:
                    if re.search(pat, pname):
                        pname = re.sub(pat, rep, pname)
                if pname.startswith(("embed_tokens", "norm", "hc_head")):
                    pname = "model." + pname
                if pname.endswith(".scale"):
                    # checkpoint scale -> CompressedTensorsFP8Linear.weight_scale [1, out]
                    scale_pname = pname[:-6] + ".weight_scale"
                    p = get_param(model, scale_pname)
                    if p is None:
                        continue
                    t = f.get_tensor(k)
                    sv = t.to(torch.float32).reshape(1, -1)
                    if sv.shape == p.shape:
                        with torch.no_grad():
                            p.copy_(sv.to(p.device))
                        filled += 1
                    del t
                    continue
                p = get_param(model, pname)
                if p is None:
                    continue
                t = f.get_tensor(k)
                if t.shape == p.shape:
                    with torch.no_grad():
                        p.copy_(t.to(p.device))
                    filled += 1
                del t

        if fi % 10 == 0:
            print(f"  shard {fi+1}/{len(shards)} filled={filled} {time.time()-t0:.0f}s", flush=True)

    print(f"填充完成 {time.time()-t0:.1f}s filled={filled}", flush=True)


def main():
    print("=== 构造模型 ===", flush=True)
    model = build_model()
    print("=== 8 卡分配 ===", flush=True)
    allocate(model)
    for i in range(8):
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: free={f/1024**3:.1f} used={torch.cuda.memory_allocated(i)/1024**3:.1f}", flush=True)
    print("=== 填充权重 ===", flush=True)
    fill_weights(model)
    # 生成
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model.eval()
    ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
    print(f"生成 prompt={ids.shape[1]}...", flush=True)
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=8, do_sample=False)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"OUTPUT: {text[:300]!r}")
    print(f"生成 {time.time()-t1:.1f}s")


if __name__ == "__main__":
    main()
