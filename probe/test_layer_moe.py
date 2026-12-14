"""阶段 4a：真实 V4-Flash 层 10 MoE——transformers 路径 vs megakernel FP8 kernel 对照。

层 0-2 是 hash_moe（bootstrap），层 3-42 标准 top-6 MoE——本测试用层 10。
运行: HIP_VISIBLE_DEVICES=0,...,7 python3 test_layer_moe.py
"""
import sys, time, struct
sys.path.insert(0, "/home/mega kernel/方案/v3/probe")
sys.path.insert(0, "/tmp/pd/kernel_build")

import torch

import v4_loader

v4_loader.apply_patches()
model, shards, cfg = v4_loader.load_model()
v4_loader.wrap_move(model)
model.eval()
print("[ready] 加载完成", flush=True)

LIDX = 10
moe = model.model.layers[LIDX].mlp
exp = moe.experts
_dev = next(exp.parameters()).device
E = exp.gate_up_proj.shape[0]
I = exp.down_proj.shape[2]
H = exp.gate_up_proj.shape[2]
K = cfg.num_experts_per_tok
print(f"[层{LIDX}] 标准顶层 MoE: E={E} I={I} H={H} K={K} 设备={_dev}", flush=True)

# ---- megakernel 所需权重（FP8 位模式 + per-col scale，均在层卡）----
W12_e4m3 = exp.gate_up_proj.view(torch.uint8).reshape(E, 2 * I, H)
scale12 = exp.gate_up_scale.squeeze(-1).float()
Wout_e4m3 = exp.down_proj.view(torch.uint8).reshape(E, H, I)
scale_wout = exp.down_scale.squeeze(-1).float()

# ---- 次正规精确表：[256] bf16 位模式 ----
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
import numpy as np
dsub = torch.from_numpy(np.array(subtbl_host, dtype=np.uint16).view(np.int16)).to(W12_e4m3.device)

# ---- bindings（FP8 分阶段）----
import os
os.environ["GPU_ARCHS"] = "gfx936"
os.environ["PYTORCH_ROCM_ARCH"] = "gfx936"
from torch.utils.cpp_extension import load
mod = load(name="bindings_fp8", sources=["/tmp/pd/kernel_build/bindings_fp8.hip"],
           build_directory="/tmp/pd/kernel_build",
           extra_cflags=["-O3"], extra_cuda_cflags=["-O3"], verbose=False)
print("[B] bindings_fp8 编译加载成功", flush=True)

# ---- 输入（decode 单 token）----
torch.manual_seed(7)
x = (torch.randn(1, 1, H, device=_dev) * 0.1).to(torch.bfloat16)

# ---- 路径 A：transformers（fp8 按需反量化 patch 路径）----
def transformers_path(x):
    with torch.no_grad():
        return moe.forward(x, None).to(_dev)

ref = transformers_path(x)

# ---- 路径 B：megakernel FP8 ----
def megakernel_path(x):
    flat = x.view(-1, H)
    with torch.no_grad():
        _, weights, indices = moe.gate(flat)
        T = flat.shape[0]
        ws = mod.make_workspace_fp8(E, T * K, H, I, flat)
        out = torch.zeros(T, H, dtype=torch.bfloat16, device=flat.device)
        mod.moe_dispatch_fp8(flat, indices.to(torch.int32), weights.to(torch.float32), E, ws)
        mod.moe_gemm1_fp8(flat, W12_e4m3, scale12, dsub, E, I, K, ws)
        mod.moe_gemm2_fp8(Wout_e4m3, scale_wout, dsub, E, H, I, T, K, ws)
        mod.moe_combine_fp8(weights.to(torch.float32), T, H, K, ws, out)
        shared = moe.shared_experts(flat).view(1, 1, H)
        return (out.view(1, 1, H).float() + shared.float()).to(torch.bfloat16)

got = megakernel_path(x)
print(f"[A] transformers: 幅值={ref.abs().max().item():.4f} | [B] megakernel: 幅值={got.abs().max().item():.4f}", flush=True)

# ---- 数值对照 ----
diff = (got.float() - ref.float()).abs()
rel = diff / (ref.float().abs() + 1e-4)
bad = (diff > 0.02 * ref.float().abs() + 1e-3).sum().item()
print(f"[对照] max_abs={diff.max().item():.5f} mean_rel={rel.mean().item():.5f} "
      f"mismatch={bad}/{H}（{bad/H*100:.1f}%）", flush=True)
# 差异 pattern 诊断
vo = ref.float().view(-1).cpu(); vf = got.float().view(-1).cpu()
badmask = (diff.view(-1).cpu() > 0.02 * vo.abs() + 1e-3)
idx = torch.nonzero(badmask).flatten()[:6]
print("  差异样例（前6）:", flush=True)
for i in idx.tolist():
    print(f"    d={i}: ref={vo[i].item():.5f} got={vf[i].item():.5f}", flush=True)
# 差异是否连续块
d = badmask.to(torch.int8)
changes = (d[1:] != d[:-1]).sum().item()
print(f"  差异块切换次数={changes}（连续块数={changes//2+1}）", flush=True)

# ---- 性能（decode 单 token）----
def bench(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000

tA = bench(lambda: transformers_path(x))
tB = bench(lambda: megakernel_path(x))
print(f"[性能] transformers: {tA:.3f} ms | megakernel FP8: {tB:.3f} ms | 提速={tA/tB:.1f}x | "
      f"43 层外推: {tA*43:.1f} → {tB*43:.1f} ms/token", flush=True)
# ---- 三方对照：GPU fp32 精确参考（解码权重 + f32 计算）----
with torch.no_grad():
    dec_gu = (exp.gate_up_proj.float() * exp.gate_up_scale).view(E, 2 * I, H)      # 精确解码 f32
    dec_wo = (exp.down_proj.float() * exp.down_scale).view(E, H, I)
    xf = x.view(-1, H).float()
    _, weights, indices = moe.gate(x)
    wf = weights.float().view(-1, K); ef = indices.to(torch.int64).view(-1, K)
    ref32 = torch.zeros(T_ := 1, H, device=xf.device)
    for t in range(T_):
        for k in range(K):
            e = ef[t, k].item()
            gu = dec_gu[e] @ xf[t]                          # [2I]
            g, u = gu[:I], gu[I:]
            g = torch.clamp(g, max=10.0); u = torch.clamp(u, -10.0, 10.0)
            act = torch.nn.functional.silu(g) * u
            ref32[t] += (dec_wo[e] @ act) * wf[t, k]
    ref32 = (ref32 + moe.shared_experts(x.view(-1, H).to(next(moe.shared_experts.parameters()).dtype).to(_dev)).float()).view(1, 1, H)
d_ref32 = (got.float() - ref32).abs()
d_tA = (transformers_path(x).float() - ref32).abs()
print(f"[三方] megakernel vs fp32参考: MAE={d_ref32.mean().item():.2e} max={d_ref32.max().item():.2e}", flush=True)
print(f"[三方] transformers vs fp32参考: MAE={d_tA.mean().item():.2e} max={d_tA.max().item():.2e}", flush=True)
print("LAYER_MOE_DONE", flush=True)
