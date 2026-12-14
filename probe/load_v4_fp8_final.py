"""V4-Flash FP8 8 卡加载 — 逐层 meta->GPU + 边填边搬（最终验证路径）。

关键突破（2026-12-11）：
- meta->CPU->全量填充->逐层搬运：第5层 OOM（CPU 265GB 常驻 + 临时副本压力）
- 逐层 meta->GPU + 立即填充：8卡全部成功（60s，每卡25.1GB）✓

已验证组件：Triton FP8 GEMM、CompressedTensorsFP8Linear、Expert FP8 按需反量化。

运行:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 load_v4_fp8_final.py
"""
import glob
import re
import time

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.compressed_tensors import replace_with_compressed_tensors_fp8_linear
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_GPU_LAYERS = 32
FP8 = torch.float8_e4m3fn

# Patch 1: Linear FP8 GEMM -> Triton
import transformers.integrations.compressed_tensors as _ct


def _fp8_mm(input, weight, scale_a, scale_b, out_dtype, bias=None):
    if scale_a.dim() == 1:
        scale_a = scale_a.unsqueeze(-1)
    if scale_b.dim() == 2 and scale_b.shape[0] == 1:
        scale_b = scale_b.t()
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm
    return triton_scaled_mm(input, weight, scale_a.contiguous(),
                            scale_b.contiguous(), out_dtype, bias)


_ct._scaled_mm_rowwise = _fp8_mm
print("[patch] Linear FP8 GEMM -> triton", flush=True)

# Patch 2: Expert 按需反量化
def _experts_forward_fp8(self, hidden_states, top_k_index, top_k_weights):
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(mask[expert_idx])
        gu = (self.gate_up_proj[expert_idx].float()
              * self.gate_up_scale[expert_idx].float()).to(hidden_states.dtype)
        dn = (self.down_proj[expert_idx].float()
              * self.down_scale[expert_idx].float()).to(hidden_states.dtype)
        cur = self._apply_gate(F.linear(hidden_states[token_idx].to(gu.dtype), gu))
        cur = F.linear(cur, dn) * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, cur.to(final.dtype))
    return final


DeepseekV4Experts.forward = _experts_forward_fp8
print("[patch] Expert forward -> on-demand dequant", flush=True)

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


def fill_shard_to_layer(layer, sf, lid):
    """把一个 shard 的权重填到已实体化的层（expert + 普通参数）。"""
    with safe_open(sf, framework="pt") as f:
        keys = set(f.keys())
        # expert
        exp = layer.mlp.experts
        for k in keys:
            m = re.match(r"layers\.\d+\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)", k)
            if not m:
                continue
            ei, wn, kind = int(m.group(1)), m.group(2), m.group(3)
            if ei >= exp.num_experts:
                continue
            t = f.get_tensor(k)
            with torch.no_grad():
                if kind == "scale":
                    sv = t.float().reshape(-1)
                    if wn == "w2":
                        exp.down_scale[ei, :sv.numel(), 0].copy_(sv)
                    else:
                        half = exp.gate_up_scale.shape[1] // 2
                        col = 0 if wn == "w1" else half
                        exp.gate_up_scale[ei, col:col + sv.numel(), 0].copy_(sv)
                else:
                    if wn in ("w1", "w3"):
                        half = exp.gate_up_proj.shape[1] // 2
                        col = 0 if wn == "w1" else half
                        exp.gate_up_proj[ei, col:col + half, :].copy_(t)
                    else:
                        exp.down_proj[ei].copy_(t)
            del t
        # 普通参数（含 shared_experts，attention）
        import os
        for k in ([] if os.environ.get("EXPERT_ONLY") else keys):
            if re.match(r"layers\.\d+\.ffn\.experts\.\d+\.", k):
                continue
            pname = k
            for pat, rep in RENAMES:
                if re.search(pat, pname):
                    pname = re.sub(pat, rep, pname)
            if pname.startswith(("embed_tokens", "norm", "hc_head")):
                pname = "model." + pname
            if pname.endswith(".scale"):
                continue  # 无 FP8 Linear，scale 在权重反量化时用
            # 层内参数路径
            try:
                obj = layer
                parts = pname.split(".")[3:]  # 跳过 model.layers.N
                for a in parts[:-1]:
                    obj = getattr(obj, a)
                p = getattr(obj, parts[-1])
            except Exception:
                continue
            if not isinstance(p, torch.nn.Parameter):
                continue
            t = f.get_tensor(k)
            if t.shape == p.shape:
                with torch.no_grad():
                    if t.dtype == FP8:
                        # 找对应 scale 反量化
                        sk = k.replace(".weight", ".scale")
                        sc = f.get_tensor(sk) if sk in keys else None
                        if sc is not None:
                            val = (t.float() * sc.float().reshape(-1, 1)).to(p.dtype)
                        else:
                            val = t.float().to(p.dtype)
                        p.copy_(val)
                    else:
                        p.copy_(t.to(p.dtype))
            del t


def main():
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    # 不做 FP8 Linear 替换：attention 权重反量化到 BF16（10% 权重），
    # 沿用 proven_loop.py 已验证的逐层加载路径
    # 所有层 expert 参数改 FP8 + scale（meta）
    for layer in model.model.layers:
        e = layer.mlp.experts
        gu, dn = e.gate_up_proj, e.down_proj
        e.gate_up_proj = torch.nn.Parameter(torch.empty(gu.shape, dtype=FP8, device="meta"))
        e.down_proj = torch.nn.Parameter(torch.empty(dn.shape, dtype=FP8, device="meta"))
        e.gate_up_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, gu.shape[1], 1), dtype=torch.float32, device="meta"))
        e.down_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, dn.shape[1], 1), dtype=torch.float32, device="meta"))
    print(f"meta 模型构造 {time.time()-t0:.1f}s", flush=True)

    # 逐层: meta->GPU + 立即填充（已验证 8 卡成功）
    shards = sorted(glob.glob(f"{MODEL}/*.safetensors"))
    for i in range(N_GPU_LAYERS):
        g = i // 4
        layer = model.model.layers[i]
        layer.to_empty(device=f"cuda:{g}")
        fill_shard_to_layer(layer, shards[i + 1], i)
        if i % 4 == 3:
            torch.cuda.synchronize(g)
            print(f"  GPU{g}: 4层 filled used={torch.cuda.memory_allocated(g)/1024**3:.1f}GB {time.time()-t0:.0f}s", flush=True)

    # 顶层模块 + embed/head
    model.model.embed_tokens.to_empty(device="cuda:0")
    model.model.norm.to_empty(device="cuda:0")
    if hasattr(model.model, "hc_head"):
        model.model.hc_head.to_empty(device="cuda:0")
    with safe_open(shards[0], framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k == "embed.weight":
                with torch.no_grad():
                    model.model.embed_tokens.weight.copy_(t.to(FP8))
    with torch.no_grad():
        model.lm_head.weight = model.model.embed_tokens.weight
    print(f"全部加载完成 {time.time()-t0:.1f}s", flush=True)

    for i in range(8):
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: used={(t-f)/1024**3:.1f} free={f/1024**3:.1f}", flush=True)

    # 生成
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model.eval()
    ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
    print(f"生成测试 prompt={ids.shape[1]}...", flush=True)
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=16, do_sample=False)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"OUTPUT: {text[:300]!r}", flush=True)
    print(f"生成 {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
