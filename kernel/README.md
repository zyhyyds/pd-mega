# HIP Kernel 目录

## 端到端生产路径（4-launch）
1. `moe_kernels.hip` — count / plan / scatter / gemm1+swiglu / gemm2 / combine（基础 6 kernel）
2. `gemm_opt.hip` — warp-per-output + uint4 向量化优化
3. `fp8_gemm.hip` — FP8 读时解压（位构造 + 次正规表 + per-col scale 外置）
4. `bindings_fp8.hip` — pybind11 分阶段绑定（workspace 由 Python 持有）
5. `v4_attention_gemm.hip` — MLA attention 结合律重排 GEMM 化（已验证，未接入端到端）

## 实验路径
- `moe_megakernel.hip` — 真正的 persistent 单 kernel（四阶段融合 + 5 次 grid_barrier），数值正确但性能不及分阶段路径
- `persistent_probe.hip` — gfx936 persistent kernel 能力探针（215 个 grid barrier 跑通）
- `mfma_check.hip` — MFMA/dot2/FP8-CVT 硬件能力查证（全部不可用）
- `baseline_raw.hip` / `test_baseline.py` / `test_kernels_raw.hip` — 正确性基准

## 编译约定
```bash
/opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -I<include_dir> <kernel>.hip -o <out>
```
注意：gfx936 无矩阵单元与 FP8 CVT，所有 GEMM 走标量 FMA + uint4；跨 phase 数组读用 `volatile`；grid barrier 先重置 cnt 后放行 gen。
