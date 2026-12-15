"""端到端混合推理：transformers 骨架 + megakernel FP8 experts（43 层）。

对照：原 fp8 按需反量化路径 vs megakernel bindings_fp8 路径
  - 生成 16 tokens 的 argmax 序列一致性
  - MoE 部分耗时（transformers 6.4ms/层 → megakernel ~1.7ms/层）

运行: HIP_VISIBLE_DEVICES=0,...,7 python3 e2e_megakernel_mix.py
"""
import sys, time, struct
sys.path.insert(0, "/home/mega kernel/方案/v3/probe")
sys.path.insert(0, "/tmp/pd/kernel_build")

import torch
import numpy as np

import v4_loader

v4_loader.apply_patches()                      # 原 fp8 按需反量化 patch
model, shards, cfg = v4_loader.load_model()
v4_loader.wrap_move(model)
model.eval()
print("[ready] 加载完成", flush=True)

tok = v4_loader  # 占位
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(v4_loader.MODEL, trust_remote_code=True)

# ---- megakernel FP8 experts forward ----
import os
os.environ["GPU_ARCHS"] = "gfx936"
os.environ["PYTORCH_ROCM_ARCH"] = "gfx936"
from torch.utils.cpp_extension import load
mod = load(name="bindings_fp8", sources=["/tmp/pd/kernel_build/bindings_fp8.hip"],
           build_directory="/tmp/pd/kernel_build",
           extra_cflags=["-O3"], extra_cuda_cflags=["-O3"], verbose=False)
print("[mk] bindings_fp8 OK", flush=True)
mod_mega = load(name="bindings_mega", sources=["/tmp/pd/kernel_build/bindings_mega.hip"],
           build_directory="/tmp/pd/kernel_build",
           extra_cflags=["-O3"], extra_cuda_cflags=["-O3"], verbose=False)
print("[mega] bindings_mega OK", file=sys.stderr, flush=True)

def _f32b_to_bf16b(f):
    u = struct.unpack('I', struct.pack('f', f))[0]
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16
def _e4m3_to_f32_host(b):
    sign = -1.0 if b & 0x80 else 1.0
    em = b & 0x7F
    e4, m4 = em >> 3, em & 7
    if e4 == 0:
        return sign * m4 * (1.0 / 512.0)
    u32 = ((b & 0x80) << 24) | ((e4 + 120) << 23) | (m4 << 20)
    return struct.unpack('f', struct.pack('I', u32))[0]
subtbl_host = [_f32b_to_bf16b(_e4m3_to_f32_host(b)) for b in range(256)]

_dsub_cache = {}
def get_dsub(dev):
    if dev not in _dsub_cache:
        _dsub_cache[dev] = torch.from_numpy(
            np.array(subtbl_host, dtype=np.uint16).view(np.int16)).to(dev)
    return _dsub_cache[dev]

_ws_cache = {}
def experts_forward_mk(self, hidden_states, top_k_index, top_k_weights):
    E = self.gate_up_proj.shape[0]
    I = self.down_proj.shape[2]
    H = self.gate_up_proj.shape[2]
    dev = hidden_states.device
    if top_k_index.dim() == 1:                 # hash 层（单专家）
        top_k_index = top_k_index.unsqueeze(1)
    K = top_k_index.shape[-1]
    T = hidden_states.shape[0]
    W12 = self.gate_up_proj.view(torch.uint8).reshape(E, 2 * I, H)
    s12 = self.gate_up_scale.squeeze(-1).float()
    Wout = self.down_proj.view(torch.uint8).reshape(E, H, I)
    swo = self.down_scale.squeeze(-1).float()
    sub = get_dsub(dev)
    wkey = (id(self), T)
    ws = _ws_cache.get(wkey)
    if ws is None:
        ws = mod.make_workspace_fp8(E, T * K, H, I, hidden_states)
        _ws_cache[wkey] = ws
    out = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
    if T == 1:
        # megakernel 单 launch（decode 段，5 次设备端栅障）
        ws["bcnt"] = torch.zeros(1, dtype=torch.int32, device=dev)
        ws["bgen"] = torch.zeros(1, dtype=torch.int32, device=dev)
        mod_mega.moe_megakernel_stage(
            hidden_states, top_k_index.to(torch.int32), top_k_weights.to(torch.float32),
            W12, s12, Wout, swo, sub, out,
            ws["hist"], ws["eoff"], ws["cursor"], ws["sorted_tok"], ws["route_w"],
            ws["inv_pos"], ws["act"], ws["rout"], ws["bcnt"], ws["bgen"],
            E, T * K, H, I, K, T)
    else:
        # prefill (T>1)：mega 的 LDS 跨 token 串扰，回退分阶段
        mod.moe_dispatch_fp8(hidden_states, top_k_index.to(torch.int32),
                             top_k_weights.to(torch.float32), E, ws)
        mod.moe_gemm1_fp8(hidden_states, W12, s12, sub, E, I, K, ws)
        mod.moe_gemm2_fp8(Wout, swo, sub, E, H, I, T, K, ws)
        mod.moe_combine_fp8(top_k_weights.to(torch.float32), T, H, K, ws, out)
    return out

# ---- 生成对照 ----
prompt = "The capital of France is"
ids = tok(prompt, return_tensors="pt").input_ids.to("cuda:0")
N_NEW = 16

# ref：原 fp8 按需反量化路径
t0 = time.time()
with torch.no_grad():
    ref = model.generate(ids, max_new_tokens=N_NEW, do_sample=False)
torch.cuda.synchronize()
t_ref = time.time() - t0
ref_tokens = ref[0][ids.shape[1]:].tolist()
print(f"[ref] 原路径生成 {N_NEW} tok: {t_ref:.1f}s ({N_NEW/t_ref:.2f} tok/s)", flush=True)
print(f"[ref] tokens: {tok.decode(ref[0][ids.shape[1]:])!r}", flush=True)

# 切换到 megakernel 路径（保存原 forward）
_orig_fwd = type(model.model.layers[10].mlp.experts).forward
type(model.model.layers[10].mlp.experts).forward = experts_forward_mk
print("[mk] experts.forward → megakernel FP8（43 层）", flush=True)

t0 = time.time()
with torch.no_grad():
    mix = model.generate(ids, max_new_tokens=N_NEW, do_sample=False)
torch.cuda.synchronize()
t_mk = time.time() - t0
mix_tokens = mix[0][ids.shape[1]:].tolist()
print(f"[mk] megakernel 路径生成 {N_NEW} tok: {t_mk:.1f}s ({N_NEW/t_mk:.2f} tok/s)", flush=True)
print(f"[mk] tokens: {tok.decode(mix[0][ids.shape[1]:])!r}", flush=True)

# ---- argmax 一致性 ----
match = sum(1 for a, b in zip(ref_tokens, mix_tokens) if a == b)
print(f"[对照] argmax 一致: {match}/{N_NEW}（{match/N_NEW*100:.0f}%）", flush=True)
if ref_tokens != mix_tokens:
    for i, (a, b) in enumerate(zip(ref_tokens, mix_tokens)):
        if a != b:
            print(f"  首个分歧 @token{i}: ref={tok.decode([a])!r} mk={tok.decode([b])!r}", flush=True)
            break
print("E2E_MIX_DONE", flush=True)
