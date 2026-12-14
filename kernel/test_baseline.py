#!/usr/bin/env python3
"""双 BW1000 baseline 测试：编译 kernel、跑 MoE 前向、测吞吐/时延。

用法：
  HIP_VISIBLE_DEVICES=0 python3 test_baseline.py --build --device 0
  HIP_VISIBLE_DEVICES=0,1 python3 test_baseline.py --two-card
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
# torch cpp_extension 的 ninja 对含空格路径解析失败，使用无空格的构建目录
BUILD_DIR = Path("/tmp/v3_moe_build")


def _prepare_build_dir():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("moe_bindings.hip", "moe_kernels.hip"):
        src = HERE / name
        dst = BUILD_DIR / name
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            dst.write_bytes(src.read_bytes())


def build_ext():
    from torch.utils.cpp_extension import load
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx936")
    _prepare_build_dir()
    return load(
        name="v3_moe_baseline",
        sources=[str(BUILD_DIR / "moe_bindings.hip")],
        extra_include_paths=[str(BUILD_DIR)],
        extra_cuda_cflags=["-O3", "-std=c++17"],
        verbose=False,
        build_directory=str(BUILD_DIR),
    )


def load_ext():
    from torch.utils.cpp_extension import load
    _prepare_build_dir()
    return load(name="v3_moe_baseline", sources=[str(BUILD_DIR / "moe_bindings.hip")],
                extra_include_paths=[str(BUILD_DIR)], extra_cuda_cflags=["-O3", "-std=c++17"],
                build_directory=str(BUILD_DIR))


def make_inputs(T, H, I, E, K, dev):
    torch.manual_seed(0)
    X = (torch.randn(T, H, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    W12 = (torch.randn(E, 2 * I, H, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    Wout = (torch.randn(E, H, I, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    eidx = torch.stack([
        torch.randperm(E, device=dev)[:K] + 0 for _ in range(T)
    ]).to(torch.int32)
    tw = torch.rand(T, K, device=dev, dtype=torch.float32)
    tw = tw / tw.sum(-1, keepdim=True)
    return X, eidx, tw, W12, Wout


def reference(X, eidx, tw, W12, Wout, I):
    """朴素 PyTorch 参考实现（用于正确性对照）。"""
    T, H = X.shape
    K = eidx.shape[1]
    E = W12.shape[0]
    out = torch.zeros(T, H, device=X.device, dtype=torch.float32)
    Xf = X.float()
    for t in range(T):
        for k in range(K):
            e = int(eidx[t, k].item())
            w12 = W12[e].float()
            wout = Wout[e].float()
            s1 = Xf[t] @ w12.T
            g, u = s1[:I], s1[I:]
            a = torch.nn.functional.silu(g) * u
            r = a @ wout.T
            out[t] += r * tw[t, k].float()
    return out.to(torch.bfloat16)


def run_single(ext, T, H, I, E, K, dev, warmup=2, iters=10, check=True):
    X, eidx, tw, W12, Wout = make_inputs(T, H, I, E, K, dev)
    fn = lambda: ext.moe_forward(X, eidx, tw, W12, Wout, I)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize(dev)
    dt = (time.perf_counter() - t0) / iters

    result = {"T": T, "H": H, "I": I, "E": E, "K": K,
              "latency_ms": dt * 1000, "tokens_per_s": T / dt}
    if check:
        out = fn()
        ref = reference(X, eidx, tw, W12, Wout, I)
        diff = (out.float() - ref.float()).abs()
        rel = diff / ref.float().abs().clamp_min(1e-6)
        result["fail_ratio"] = float((rel > 1e-3).float().mean())
        result["max_abs_err"] = float(diff.max())
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--two-card", action="store_true")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--H", type=int, default=4096)
    ap.add_argument("--I", type=int, default=1280)
    ap.add_argument("--E", type=int, default=256)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    ext = build_ext() if args.build else load_ext()
    print(f"torch={torch.__version__} devices={torch.cuda.device_count()}")

    cases = [(args.T, args.H, args.I, args.E, args.K)]
    if args.T == 256:  # 附加快照用例
        cases += [(512, 4096, 1280, 256, 4), (1024, 4096, 1280, 256, 8)]

    devs = [args.device]
    if args.two_card:
        devs = [0, 1]

    all_results = []
    for d in devs:
        for T, H, I, E, K in cases:
            r = run_single(ext, T, H, I, E, K, f"cuda:{d}",
                           iters=args.iters, check=not args.no_check)
            r["device"] = d
            all_results.append(r)
            print(f"dev{d} T={T} H={H} E={E} K={K}: "
                  f"{r['latency_ms']:.3f} ms  {r['tokens_per_s']:.0f} tok/s"
                  + (f"  fail={r['fail_ratio']:.4f}" if "fail_ratio" in r else ""))

    print("\n=== baseline 汇总 ===")
    for r in all_results:
        print(r)


if __name__ == "__main__":
    main()
