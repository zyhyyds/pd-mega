"""V4-Flash FP8 8 卡全 GPU 加载 + 生成（最终版）。

核心修复链（2026-12-11）：
1. HIP context 预热：每卡先小张量初始化，再大块分配（解决跨卡分配失败）
2. 43 层全 GPU：FP8 每层 6.13GB，每卡 5-6 层 ≈ 37GB，无需 CPU offload
3. 逐层 meta->GPU + 立即填充（绕开 transformers materialize 双缓冲）
4. Expert FP8 按需反量化（grouped_mm 不支持 FP8）
5. forward hook 层间搬数据（手动 device_map 没有 accelerate 的自动搬运）
6. 顶层 meta 模块兜底 to_empty

运行:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 load_v4_fp8_allgpu.py
"""
import glob
import re
import time

import torch
import torch.nn.functional as _F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
FP8 = torch.float8_e4m3fn
# 43 层全 GPU 分配（每卡 5-6 层）
RANGES = [(0, 5), (5, 10), (10, 15), (15, 20),
          (20, 26), (26, 32), (32, 38), (38, 43)]


def layer_gpu(i):
    for g, (a, b) in enumerate(RANGES):
        if a <= i < b:
            return g
    return 7


print("=== Step 0: 8 卡 context 预热 ===", flush=True)
for d in range(8):
    _w = torch.zeros(1024, device=f"cuda:{d}")
    torch.cuda.synchronize(d)
print("预热完成", flush=True)

# === Expert 按需反量化 patch ===
def _experts_forward_fp8(self, hidden_states, top_k_index, top_k_weights):
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = _F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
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
        gate_up = _F.linear(hidden_states[token_idx].to(gu.dtype), gu)
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        act = _F.silu(gate) * up
        cur = _F.linear(act, dn) * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, cur.to(final.dtype))
    return final


from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts
DeepseekV4Experts.forward = _experts_forward_fp8
print("[patch] Expert on-demand dequant", flush=True)

t0 = time.time()
cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
with init_empty_weights():
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
for layer in m.model.layers:
    e = layer.mlp.experts
    gu, dn = e.gate_up_proj, e.down_proj
    e.gate_up_proj = torch.nn.Parameter(torch.empty(gu.shape, dtype=FP8, device="meta"))
    e.down_proj = torch.nn.Parameter(torch.empty(dn.shape, dtype=FP8, device="meta"))
    e.gate_up_scale = torch.nn.Parameter(
        torch.empty((e.num_experts, gu.shape[1], 1), dtype=torch.float32, device="meta"))
    e.down_scale = torch.nn.Parameter(
        torch.empty((e.num_experts, dn.shape[1], 1), dtype=torch.float32, device="meta"))
print(f"meta 模型 {time.time()-t0:.1f}s", flush=True)

shards = sorted(glob.glob(f"{MODEL}/*.safetensors"))


def fill_expert(layer, sf):
    with safe_open(sf, framework="pt") as f:
        keys = set(f.keys())
        e = layer.mlp.experts
        for k in keys:
            mm = re.match(r"layers\.\d+\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)", k)
            if not mm:
                continue
            ei, wn, kind = int(mm.group(1)), mm.group(2), mm.group(3)
            if ei >= e.num_experts:
                continue
            t = f.get_tensor(k)
            with torch.no_grad():
                if kind == "scale":
                    sv = t.float().reshape(-1)
                    if wn == "w2":
                        e.down_scale[ei, :sv.numel(), 0].copy_(sv)
                    else:
                        half = e.gate_up_scale.shape[1] // 2
                        col = 0 if wn == "w1" else half
                        e.gate_up_scale[ei, col:col+sv.numel(), 0].copy_(sv)
                else:
                    if wn in ("w1", "w3"):
                        half = e.gate_up_proj.shape[1] // 2
                        col = 0 if wn == "w1" else half
                        e.gate_up_proj[ei, col:col+half, :].copy_(t)
                    else:
                        e.down_proj[ei].copy_(t)
            del t


RENAMES = [
    (r"\.attn\.", ".self_attn."), (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.indexer\.compressor\.", ".compressor.indexer."),
    (r"\.indexer\.weights_proj\.", ".compressor.indexer.scorer.weights_proj."),
    (r"\.indexer\.wq_b\.", ".compressor.indexer.q_b_proj."),
    (r"\.wgate\.", ".gate_proj."),
    (r"\.ape$", r".position_bias"),
    (r"^hc_head_fn$", "hc_head.hc_fn"), (r"^hc_head_base$", "hc_head.hc_base"),
    (r"^hc_head_scale$", "hc_head.hc_scale"),
    (r"\.ffn\.", ".mlp."),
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


UNMATCHED = []


def fill_layer_all(layer, sf):
    """expert + 普通参数（attention FP8 反量化到层 dtype=BF16）。"""
    global UNMATCHED
    fill_expert(layer, sf)
    matched = 0
    unmatched = UNMATCHED
    with safe_open(sf, framework="pt") as f:
        keys = set(f.keys())
        for k in keys:
            if re.match(r"layers\.\d+\.ffn\.experts\.\d+\.", k) or k.endswith(".scale"):
                continue
            pname = k
            for pat, rep in RENAMES:
                if re.search(pat, pname):
                    pname = re.sub(pat, rep, pname)
            if pname.startswith("layers."):
                pname = "model." + pname
            parts = pname.split(".")  # model, layers, N, ... 层内路径
            if len(parts) < 4 or parts[1] != "layers":
                continue
            try:
                obj = layer
                for a in parts[3:-1]:
                    obj = getattr(obj, a)
                p = getattr(obj, parts[-1])
            except AttributeError:
                unmatched.append(pname)
                continue
            if not isinstance(p, (torch.nn.Parameter, torch.Tensor)):
                continue
            t = f.get_tensor(k)
            if t.shape == p.shape:
                with torch.no_grad():
                    if t.dtype == FP8:
                        sk = k.replace(".weight", ".scale")
                        sc = f.get_tensor(sk) if sk in keys else None
                        if sc is not None:
                            val = (t.float() * sc.float().reshape(-1, 1)).to(p.dtype)
                        else:
                            val = t.float().to(p.dtype)
                        p.copy_(val)
                    else:
                        p.copy_(t.to(p.dtype))
                matched += 1
            else:
                unmatched.append(f"{k}:shape")
            del t
    print(f"    layer shard 普通参数填充 matched={matched}", flush=True)


print("=== Step 1: 逐层 meta->GPU + 填充（43 层全 GPU）===", flush=True)
for i in range(N_LAYERS):
    g = layer_gpu(i)
    layer = m.model.layers[i]
    layer.to_empty(device=f"cuda:{g}")
    fill_layer_all(layer, shards[i + 1])
    a, b = RANGES[g]
    if i == b - 1:
        torch.cuda.synchronize(g)
        print(f"  GPU{g}: 层{a}-{b-1} filled used={torch.cuda.memory_allocated(g)/1024**3:.1f}GB {time.time()-t0:.0f}s", flush=True)

print("=== Step 2: 顶层模块 ===", flush=True)
m.model.embed_tokens.to_empty(device="cuda:0")
m.model.norm.to_empty(device="cuda:0")
if hasattr(m.model, "rotary_emb"):
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryEmbedding
    m.model.rotary_emb = DeepseekV4RotaryEmbedding(cfg).to("cuda:0")  # 重新构造，重算 inv_freq
    print("  rotary_emb 重建（inv_freq 重算）", flush=True)
if hasattr(m.model, "hc_head"):
    m.model.hc_head.to_empty(device="cuda:0")
# 兜底：所有仍处 meta 的子模块 -> cuda:0
for name, mod in m.model.named_children():
    if name == "layers":
        continue
    has_meta = (any(p.device.type == "meta" for p in mod.parameters())
                or any(b.device.type == "meta" for b in mod.buffers()))
    if has_meta:
        mod.to_empty(device="cuda:0")
        print(f"  [兜底] {name} -> cuda:0", flush=True)
with safe_open(shards[0], framework="pt") as f:
    t = f.get_tensor("embed.weight")
    with torch.no_grad():
        m.model.embed_tokens.weight.copy_(t.float().to(torch.bfloat16))
with safe_open(shards[44], framework="pt") as f:  # shard 45: norm/hc_head/head
    for k in set(f.keys()):
        if k == "head.weight":
            continue  # lm_head tied 到 embed
        if k.startswith("mtp."):
            continue
        pname = k
        for pat, rep in RENAMES:
            if re.search(pat, pname):
                pname = re.sub(pat, rep, pname)
        if pname.startswith(("embed_tokens", "norm", "hc_head")):
            pname = "model." + pname
        parts = pname.split(".")
        try:
            obj = m
            for a in parts[:-1]:
                obj = getattr(obj, a)
            p = getattr(obj, parts[-1])
        except AttributeError:
            print(f"  [顶层未匹配] {k} -> {pname}", flush=True)
            continue
        if isinstance(p, torch.nn.Parameter):
            t = f.get_tensor(k)
            if t.shape == p.shape:
                with torch.no_grad():
                    p.copy_(t.to(p.dtype))
                print(f"  [顶层] {k} -> {pname} 填充", flush=True)
            else:
                print(f"  [顶层形状不符] {k}: {tuple(t.shape)} vs {tuple(p.shape)}", flush=True)
            del t
with torch.no_grad():
    m.lm_head.weight = m.model.embed_tokens.weight
print(f"顶层就绪 {time.time()-t0:.1f}s", flush=True)

# meta 残留检查
left = [n for n, p in m.named_parameters() if p.device.type == "meta"]
print(f"UNMATCHED 层内未匹配 key 数: {len(UNMATCHED)}", flush=True)
for u in UNMATCHED[:6]:
    print(f"  {u}", flush=True)
print(f"meta 残留参数: {len(left)}", flush=True)
if left[:3]:
    print("  示例:", left[:3], flush=True)

print("=== Step 3: 层间数据搬运（monkey-patch forward）===", flush=True)
def _to_dev(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, tuple):
        return tuple(_to_dev(v, device) for v in x)
    if isinstance(x, list):
        return [_to_dev(v, device) for v in x]
    if isinstance(x, dict):
        return {k: _to_dev(v, device) for k, v in x.items()}
    return x


def _wrap_move(module, device):
    orig = module.forward
    def forward(*args, **kwargs):
        na = tuple(_to_dev(a, device) for a in args)
        nk = {k: _to_dev(v, device) for k, v in kwargs.items()}
        return orig(*na, **nk)
    module.forward = forward

for i in range(N_LAYERS):
    _wrap_move(m.model.layers[i], f"cuda:{layer_gpu(i)}")
_wrap_move(m.model.norm, "cuda:0")
if hasattr(m.model, "hc_head"):
    _wrap_move(m.model.hc_head, "cuda:0")
if hasattr(m.model, "rotary_emb"):
    _wrap_move(m.model.rotary_emb, "cuda:0")
print("搬运包装完成", flush=True)

for i in range(8):
    f, t = torch.cuda.mem_get_info(i)
    print(f"  GPU{i}: used={(t-f)/1024**3:.1f} free={f/1024**3:.1f}", flush=True)

print("=== Step 4: 生成 ===", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
m.eval()
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
print(f"prompt={ids.shape[1]}", flush=True)
t1 = time.time()
with torch.no_grad():
    out = m.generate(ids, max_new_tokens=16, do_sample=False)
text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
raw = tok.decode(out[0][ids.shape[1]:])
print(f"OUTPUT: {text[:300]!r}", flush=True)
print(f"RAW: {raw[:300]!r}", flush=True)
print(f"TOKEN_IDS: {out[0][ids.shape[1]:].tolist()}", flush=True)
print(f"生成 {time.time()-t1:.1f}s", flush=True)
print("ALL SUCCESS", flush=True)
