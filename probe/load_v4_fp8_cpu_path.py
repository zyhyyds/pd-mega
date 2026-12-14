"""V4-Flash FP8 8 卡加载 — meta->CPU->逐层GPU 路径（绕过 DCU 驱动竞态）。

关键突破：
- meta->GPU 直接 to_empty 会在第 2-3 张卡 OOM（DCU 驱动竞态）
- meta->CPU->逐层 .to(cuda) 稳定成功（每卡 25GB，20s）

其余复用已验证组件：
- Triton FP8 GEMM（diff 1e-5）
- CompressedTensorsFP8Linear 替换 + scale patch
- Expert FP8 存储 + 按需反量化
- 逐 shard FP8 填充（不反量化）

运行:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 load_v4_fp8_cpu_path.py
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
from transformers.integrations.compressed_tensors import replace_with_compressed_tensors_fp8_linear
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
FP8 = torch.float8_e4m3fn

# ---------- Patch 1: Linear FP8 GEMM -> Triton ----------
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
        gu = self.gate_up_proj[expert_idx].float() * self.gate_up_scale[expert_idx].float()
        dn = self.down_proj[expert_idx].float() * self.down_scale[expert_idx].float()
        gu = gu.to(hidden_states.dtype)
        dn = dn.to(hidden_states.dtype)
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


def build_model_cpu():
    """构造 meta 模型 + FP8 替换 + expert FP8，然后整体 to_empty 到 CPU。"""
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    replace_with_compressed_tensors_fp8_linear(
        model, targets=["Linear"], ignore=["re:.*attn.wo_a.*"],
        modules_to_not_convert=[],
    )
    for layer in model.model.layers:
        e = layer.mlp.experts
        gu, dn = e.gate_up_proj, e.down_proj
        e.gate_up_proj = torch.nn.Parameter(torch.empty(gu.shape, dtype=FP8, device="meta"))
        e.down_proj = torch.nn.Parameter(torch.empty(dn.shape, dtype=FP8, device="meta"))
        e.gate_up_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, gu.shape[1], 1), dtype=torch.float32, device="meta"))
        e.down_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, dn.shape[1], 1), dtype=torch.float32, device="meta"))
    model.to_empty(device="cpu")
    gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3
    print(f"模型 CPU 就绪 {time.time()-t0:.1f}s, {gb:.1f} GB", flush=True)
    return model


def fill_weights_cpu(model):
    """逐 shard 填 FP8 权重到 CPU 参数。"""
    shards = sorted(glob.glob(f"{MODEL}/*.safetensors"))
    t0 = time.time()
    filled = 0
    expert_layers = 0
    for fi, sf in enumerate(shards):
        with safe_open(sf, framework="pt") as f:
            keys = set(f.keys())
            lid_set = sorted({int(m.group(1)) for k in keys if (m := re.match(r"layers\.(\d+)\.", k))})
            lid = lid_set[0] if lid_set else -1
            if lid >= 0 and lid < N_LAYERS:
                layer = model.model.layers[lid]
                exp = layer.mlp.experts
                for k in keys:
                    m = re.match(r"layers\.\d+\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)", k)
                    if not m:
                        continue
                    ei, wn, kind = int(m.group(1)), m.group(2), m.group(3)
                    if ei >= exp.num_experts:
                        continue
                    t = f.get_tensor(k)
                    if kind == "scale":
                        sv = t.float().reshape(-1)
                        with torch.no_grad():
                            if wn == "w2":
                                exp.down_scale[ei, :sv.numel(), 0].copy_(sv)
                            else:
                                half = exp.gate_up_scale.shape[1] // 2
                                col = 0 if wn == "w1" else half
                                exp.gate_up_scale[ei, col:col + sv.numel(), 0].copy_(sv)
                    else:
                        with torch.no_grad():
                            if wn in ("w1", "w3"):
                                half = exp.gate_up_proj.shape[1] // 2
                                col = 0 if wn == "w1" else half
                                exp.gate_up_proj[ei, col:col + half, :].copy_(t)
                            else:
                                exp.down_proj[ei].copy_(t)
                    del t
                expert_layers += 1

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
                    sp = get_param(model, pname[:-6] + ".weight_scale")
                    if sp is None:
                        continue
                    sv = f.get_tensor(k).float().reshape(1, -1)
                    if sv.shape == sp.shape:
                        with torch.no_grad():
                            sp.copy_(sv)
                        filled += 1
                    continue
                p = get_param(model, pname)
                if p is None:
                    continue
                t = f.get_tensor(k)
                if t.shape == p.shape:
                    with torch.no_grad():
                        p.copy_(t.to(p.dtype))
                    filled += 1
                del t
        if fi % 10 == 0:
            print(f"  shard {fi+1}/{len(shards)} expert_layers={expert_layers} filled={filled} {time.time()-t0:.0f}s", flush=True)
    print(f"权重填充完成 {time.time()-t0:.1f}s, expert层={expert_layers}, 普通参数={filled}", flush=True)


def move_to_gpus(model):
    """逐层 CPU -> GPU（验证成功的路径，带同步+sleep）。"""
    t0 = time.time()
    # 逐参数搬运：避免整层 .to() 产生大临时副本（实测整层第5层 OOM）
    def move_module(mod, device):
        for name, param in list(mod.named_parameters()):
            with torch.no_grad():
                param.data = param.data.to(device)
        for name, buf in list(mod.named_buffers()):
            with torch.no_grad():
                buf.data = buf.data.to(device)

    for i in range(32):  # 32 层上 GPU，4 层/卡
        g = i // 4
        move_module(model.model.layers[i], f"cuda:{g}")
        if i % 4 == 3:
            torch.cuda.synchronize(g)
            print(f"  GPU{g}: 4层 {time.time()-t0:.0f}s used={torch.cuda.memory_allocated(g)/1024**3:.1f}GB", flush=True)
            time.sleep(0.5)
    # 顶层模块
    for mod in [model.model.embed_tokens, model.model.norm]:
        move_module(mod, "cuda:0")
    if hasattr(model.model, "hc_head"):
        move_module(model.model.hc_head, "cuda:0")
    with torch.no_grad():
        model.lm_head.weight = model.model.embed_tokens.weight
    for i in range(8):
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: used={(t-f)/1024**3:.1f} free={f/1024**3:.1f}", flush=True)
    print(f"8 卡搬运完成 {time.time()-t0:.1f}s", flush=True)


def main():
    print("=== 构造模型 (meta->CPU) ===", flush=True)
    model = build_model_cpu()
    print("=== 填充 FP8 权重 ===", flush=True)
    fill_weights_cpu(model)
    print("=== 逐层搬运到 8 卡 ===", flush=True)
    move_to_gpus(model)
    print("=== 生成测试 ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model.eval()
    ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=16, do_sample=False)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"OUTPUT: {text[:300]!r}", flush=True)
    print(f"生成 {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
