# HIP Kernel 目录

## v2 融合 decode 运行路径

| 文件 | 作用 |
|---|---|
| `moe_megakernel.hip` / `bindings_mega.hip` | 单 token MoE megakernel（单次 launch：GEMM1+SwiGLU、GEMM2、combine） |
| `v4_attention_decode.hip` | 解码注意力融合 kernel（score/mask/sink softmax/output 与共轭 RoPE） |
| `bf16_gemv.hip` | 单 token BF16 GEMV（attention 投影与 grouped `o_a_proj`） |
| `v4_compressor_decode.hip` | HCA/CSA/Indexer 单窗口压缩（softmax 聚合 + RMSNorm + RoPE） |
| `hc_decode.hip` / `bindings_hc.hip` | Hyper-Connection 解码（投影、pre/post/comb、Sinkhorn、collapse） |
| `bindings_attn.hip` | attention / compressor / GEMV 的 pybind 入口 |

## 历史实验与基线（保留供报告复现）

- `baseline_raw.hip` / `test_baseline.py` / `test_kernels_raw.hip` / `moe_py_wrapper.py` — MoE 正确性基准
- `moe_kernels.hip` / `gemm_opt.hip` / `fp8_gemm.hip` / `bindings_fp8.hip` — 早期分阶段 FP8 MoE 路径
- `moe_bindings.hip` / `moe_bindings_hip.hip` / `bindings_v4.hip` — 早期绑定原型
- `v4_attention.hip` / `v4_attention_gemm.hip` — 早期 MLA attention 对照实现
- `persistent_probe.hip` — gfx936 persistent kernel / grid barrier 探针
- `mfma_check.hip` — MFMA / dot2 / FP8-CVT 硬件能力查证

## 编译约定

```bash
/opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -I<include_dir> <kernel>.hip -o <out>
```

v2 扩展通过 `probe/hip_extension.py` 按源码哈希缓存编译产物。gfx936 无矩阵单元与 FP8 CVT，所有 GEMM 走标量 FMA + 向量化；跨 phase 数组读用 `volatile`；grid barrier 先重置计数再放行代数。
