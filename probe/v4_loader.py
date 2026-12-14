"""V4-Flash 8 卡加载链路（供 PD 节点脚本复用）。

从 load_v4_fp8_allgpu.py 抽取：预热 / meta 构造 / 逐层加载 / 顶层 / 搬运包装。
"""
import glob
import re
import time

import torch
import torch.nn.functional as _F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Experts,
    DeepseekV4RotaryEmbedding,
)

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_LAYERS = 43
FP8 = torch.float8_e4m3fn
RANGES = [(0, 5), (5, 10), (10, 15), (15, 20),
          (20, 26), (26, 32), (32, 38), (38, 43)]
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


def layer_gpu(i):
    for g, (a, b) in enumerate(RANGES):
        if a <= i < b:
            return g
    return 7


def warmup():
    for d in range(8):
        _w = torch.zeros(1024, device=f"cuda:{d}")
        torch.cuda.synchronize(d)


def apply_patches():
    import transformers.integrations.compressed_tensors as _ct  # noqa: F401（占位，attention 走反量化 BF16）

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

    DeepseekV4Experts.forward = _experts_forward_fp8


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


def load_model():
    """完整加载链路，返回 (model, shards, cfg)。"""
    t0 = time.time()
    warmup()
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    for layer in model.model.layers:
        e = layer.mlp.experts
        gu, dn = e.gate_up_proj, e.down_proj
        e.gate_up_proj = torch.nn.Parameter(torch.empty(gu.shape, dtype=FP8, device="meta"))
        e.down_proj = torch.nn.Parameter(torch.empty(dn.shape, dtype=FP8, device="meta"))
        e.gate_up_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, gu.shape[1], 1), dtype=torch.float32, device="meta"))
        e.down_scale = torch.nn.Parameter(
            torch.empty((e.num_experts, dn.shape[1], 1), dtype=torch.float32, device="meta"))
    shards = sorted(glob.glob(f"{MODEL}/*.safetensors"))
    for i in range(N_LAYERS):
        g = layer_gpu(i)
        layer = model.model.layers[i]
        layer.to_empty(device=f"cuda:{g}")
        fill_layer_all(layer, shards[i + 1])
        a, b = RANGES[g]
        if i == b - 1:
            torch.cuda.synchronize(g)
            print(f"  GPU{g}: 层{a}-{b-1} {time.time()-t0:.0f}s", flush=True)
    model.model.embed_tokens.to_empty(device="cuda:0")
    model.model.norm.to_empty(device="cuda:0")
    model.model.rotary_emb = DeepseekV4RotaryEmbedding(cfg).to("cuda:0")
    if hasattr(model.model, "hc_head"):
        model.model.hc_head.to_empty(device="cuda:0")
    for name, mod in model.model.named_children():
        if name == "layers":
            continue
        if any(p.device.type == "meta" for p in mod.parameters()) or \
           any(b.device.type == "meta" for b in mod.buffers()):
            mod.to_empty(device="cuda:0")
    with safe_open(shards[0], framework="pt") as f:
        t = f.get_tensor("embed.weight")
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(t.float().to(torch.bfloat16))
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
                obj = model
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
        model.lm_head.weight = model.model.embed_tokens.weight
    print(f"[load] 完成 {time.time()-t0:.1f}s", flush=True)
    return model, shards, cfg


def wrap_move(model):
    """层间数据搬运（monkey-patch，递归 tensor/tuple/list/dict）。"""
    def _to_dev(x, device):
        if isinstance(x, torch.Tensor):
            return x.to(device)
        if isinstance(x, (tuple, list)):
            return type(x)(_to_dev(v, device) for v in x)
        if isinstance(x, dict):
            return {k: _to_dev(v, device) for k, v in x.items()}
        return x

    def _wrap(module, device):
        orig = module.forward
        def forward(*args, **kwargs):
            na = tuple(_to_dev(a, device) for a in args)
            nk = {k: _to_dev(v, device) for k, v in kwargs.items()}
            return orig(*na, **nk)
        module.forward = forward

    for i in range(N_LAYERS):
        _wrap(model.model.layers[i], f"cuda:{layer_gpu(i)}")
    _wrap(model.model.norm, "cuda:0")
    if hasattr(model.model, "hc_head"):
        _wrap(model.model.hc_head, "cuda:0")
    if hasattr(model.model, "rotary_emb"):
        _wrap(model.model.rotary_emb, "cuda:0")
