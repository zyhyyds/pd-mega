"""V4-Flash 8 卡 FP8 完整性能基准。

1. batch size 扫描 1/2/4/8/16（decode 聚合吞吐）
2. prefill 长度扫描 128/512/1024/2048
3. 长生成稳定性 64/128/256
4. KV cache 容量估算
运行:  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 bench_v4_full.py
"""
import glob
import json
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
RANGES = [(0, 5), (5, 10), (10, 15), (15, 20),
          (20, 26), (26, 32), (32, 38), (38, 43)]


def layer_gpu(i):
    for g, (a, b) in enumerate(RANGES):
        if a <= i < b:
            return g
    return 7


for d in range(8):
    _w = torch.zeros(1024, device=f"cuda:{d}")
    torch.cuda.synchronize(d)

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


from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts, DeepseekV4RotaryEmbedding
DeepseekV4Experts.forward = _experts_forward_fp8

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

shards = sorted(glob.glob(f"{MODEL}/*.safetensors"))
RENAMES = [
    (r"\.attn\.", ".self_attn."), (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.indexer\.compressor\.", ".compressor.indexer."),
    (r"\.indexer\.weights_proj\.", ".compressor.indexer.scorer.weights_proj."),
    (r"\.indexer\.wq_b\.", ".compressor.indexer.q_b_proj."),
    (r"\.wgate\.", ".gate_proj."), (r"\.ape$", ".position_bias"),
    (r"\.ffn\.", ".mlp."), (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_attn_fn$", ".attn_hc.fn"), (r"\.hc_attn_base$", ".attn_hc.base"),
    (r"\.hc_attn_scale$", ".attn_hc.scale"), (r"\.hc_ffn_fn$", ".ffn_hc.fn"),
    (r"\.hc_ffn_base$", ".ffn_hc.base"), (r"\.hc_ffn_scale$", ".ffn_hc.scale"),
    (r"\.attn_sink$", ".sinks"), (r"\.wq_a\.", ".q_a_proj."),
    (r"\.wq_b\.", ".q_b_proj."), (r"\.wkv\.", ".kv_proj."),
    (r"\.wo_a\.", ".o_a_proj."), (r"\.wo_b\.", ".o_b_proj."),
    (r"\.q_norm\.", ".q_a_norm."), (r"\.norm\.", ".kv_norm."),
    (r"\.gate\.bias$", ".gate.e_score_correction_bias"),
    (r"\.shared_experts\.w1\.", ".shared_experts.gate_proj."),
    (r"\.shared_experts\.w2\.", ".shared_experts.down_proj."),
    (r"\.shared_experts\.w3\.", ".shared_experts.up_proj."),
]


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


def fill_layer_all(layer, sf):
    fill_expert(layer, sf)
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
            parts = pname.split(".")
            if len(parts) < 4 or parts[1] != "layers":
                continue
            try:
                obj = layer
                for a in parts[3:-1]:
                    obj = getattr(obj, a)
                p = getattr(obj, parts[-1])
            except AttributeError:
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
                            p.copy_((t.float() * sc.float().reshape(-1, 1)).to(p.dtype))
                        else:
                            p.copy_(t.float().to(p.dtype))
                    else:
                        p.copy_(t.to(p.dtype))
            del t


print("[load] 43 层加载中...", flush=True)
for i in range(N_LAYERS):
    g = layer_gpu(i)
    layer = m.model.layers[i]
    layer.to_empty(device=f"cuda:{g}")
    fill_layer_all(layer, shards[i + 1])
    a, b = RANGES[g]
    if i == b - 1:
        torch.cuda.synchronize(g)
        print(f"  GPU{g}: 层{a}-{b-1} {time.time()-t0:.0f}s", flush=True)

m.model.embed_tokens.to_empty(device="cuda:0")
m.model.norm.to_empty(device="cuda:0")
m.model.rotary_emb = DeepseekV4RotaryEmbedding(cfg).to("cuda:0")
if hasattr(m.model, "hc_head"):
    m.model.hc_head.to_empty(device="cuda:0")
for name, mod in m.model.named_children():
    if name == "layers":
        continue
    if any(p.device.type == "meta" for p in mod.parameters()) or \
       any(b.device.type == "meta" for b in mod.buffers()):
        mod.to_empty(device="cuda:0")
with safe_open(shards[0], framework="pt") as f:
    t = f.get_tensor("embed.weight")
    with torch.no_grad():
        m.model.embed_tokens.weight.copy_(t.float().to(torch.bfloat16))
with safe_open(shards[44], framework="pt") as f:
    for k in set(f.keys()):
        if k == "head.weight" or k.startswith("mtp."):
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
            continue
        if isinstance(p, (torch.nn.Parameter, torch.Tensor)):
            tt = f.get_tensor(k)
            if tt.shape == p.shape:
                with torch.no_grad():
                    p.copy_(tt.to(p.dtype))
            del tt
with torch.no_grad():
    m.lm_head.weight = m.model.embed_tokens.weight
print(f"[load] 完成 {time.time()-t0:.1f}s", flush=True)


def _to_dev(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(_to_dev(v, device) for v in x)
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

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
m.eval()
R = {"gpu_mem_GB": [round((torch.cuda.mem_get_info(i)[1]-torch.cuda.mem_get_info(i)[0])/1024**3, 1) for i in range(8)]}
print(f"[mem] {R['gpu_mem_GB']}", flush=True)

# 热身一次
ids0 = tok("warmup", return_tensors="pt").input_ids.to("cuda:0")
with torch.no_grad():
    m.generate(ids0, max_new_tokens=4, do_sample=False)
print("[warm] done", flush=True)

# ---- 1) prefill 长度扫描 ----
print("=== prefill 扫描 ===", flush=True)
R["prefill"] = {}
for plen in [128, 512, 1024, 2048]:
    ids = tok({"text": "hello "}, return_tensors="pt").input_ids if False else None
    long_ids = torch.randint(1000, 50000, (1, plen), device="cuda:0")
    with torch.no_grad():
        torch.cuda.synchronize()
        t1 = time.time()
        m(input_ids=long_ids)
        torch.cuda.synchronize()
        dt = time.time() - t1
    tps = plen / dt
    R["prefill"][plen] = {"s": round(dt, 2), "tok_s": round(tps, 1)}
    print(f"  prefill {plen} tokens: {dt:.2f}s = {tps:.1f} tok/s", flush=True)

# ---- 2) batch size 扫描 ----
print("=== batch 扫描 (32 new tokens each) ===", flush=True)
R["decode_batch"] = {}
for bs in [1, 2, 4, 8, 16]:
    prompts = ["test %d" % i for i in range(bs)]
    bids = tok(prompts, return_tensors="pt", padding=True, padding_side="left").input_ids.to("cuda:0")
    with torch.no_grad():
        torch.cuda.synchronize()
        t1 = time.time()
        out = m.generate(bids, max_new_tokens=32, do_sample=False)
        torch.cuda.synchronize()
        dt = time.time() - t1
    n = (out.shape[1] - bids.shape[1]) * bs
    agg = n / dt
    per = dt / 32
    R["decode_batch"][bs] = {"aggregate_tok_s": round(agg, 2), "s_per_step": round(per, 3), "total_s": round(dt, 1)}
    print(f"  batch={bs}: {agg:.2f} tok/s 聚合 | {per*1000:.0f} ms/step", flush=True)

# ---- 3) 长生成稳定性 ----
print("=== 长生成 ===", flush=True)
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
R["long_gen"] = {}
for n_tok in [64, 128, 256]:
    with torch.no_grad():
        torch.cuda.synchronize()
        t1 = time.time()
        out = m.generate(ids, max_new_tokens=n_tok, do_sample=False)
        torch.cuda.synchronize()
        dt = time.time() - t1
    r = n_tok / dt
    R["long_gen"][n_tok] = {"s": round(dt, 1), "tok_s": round(r, 3)}
    print(f"  {n_tok} tokens: {dt:.1f}s = {r:.3f} tok/s", flush=True)

# ---- 4) KV cache 容量估算 ----
kv_per_tok_per_layer = (512 + 64) * 2  # bf16
kv_per_tok = kv_per_tok_per_layer * N_LAYERS  # bytes
free_total = sum(64 - R["gpu_mem_GB"][i] for i in range(8))
est_ctx = int(free_total * 1024**3 / kv_per_tok)
R["kv_cache"] = {"bytes_per_token": kv_per_tok, "free_GB": round(free_total, 1),
                 "est_max_context_tokens": est_ctx}
print(f"=== KV 估算 ===\n  每 token KV: {kv_per_tok} B\n  8 卡剩余: {free_total:.1f} GB\n  理论最大上下文 ≈ {est_ctx:,} tokens", flush=True)

with open("/tmp/v4_bench_full.json", "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print("BENCH_DONE", flush=True)
