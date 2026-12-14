# 真正的 Persistent Megakernel 实现与实测（2026-12-14）

## 实现

`moe_megakernel.hip`：**单 kernel 完成一层 MoE 的全部计算**，phase 间用设备端 grid_barrier 交接（无需 CPU 同步）：

| Phase | 计算 | 并行方式 |
|---|---|---|
| 0a | hist 清零 | 单线程 |
| 0b | count（atomicAdd） | 全线程 |
| 0c | plan（前缀和 + cursor 清零） | 单线程 |
| 0d | scatter（eoff[e] + atomicAdd 得全局排序位置） | 全线程 |
| 1 | GEMM1+SwiGLU（FP8 读时解压 + per-col scale + clamp10） | warp-per-output + LDS + lane 分段 |
| 2 | GEMM2 | thread-per-output + k 循环 |
| 3 | combine → bf16 输出 | thread-per-output + volatile 读跨 phase 数组 |

- grid_barrier 采用 `persistent_probe.hip` 已验证范式（先重置 cnt → fence → 放行 gen，代数存 shared）
- 跨 phase 数组读用 volatile 指针强制可见性
- 参数：T=1,K=6,R=6,E=256,I=2048,H=4096（真实 V4-Flash 单层形状）

## 实测（BW1000，20 次均值）

| 指标 | 结果 |
|---|---|
| **数值正确性** | MAE=4.9e-03（输出幅值 2.786，相对 0.18%，bf16 舍入级）✅ |
| **单 kernel launch** | **3.31 ms/layer**（grid=96~128 最优） |
| grid=64 | 3.33 ms；grid=192 → 3.78；grid=256 → 4.01；grid=512 → 6.94（barrier 开销随 block 数增长） |
| 对照：4-launch bindings_fp8 | **1.7 ms/layer**（之前实测） |

## 结论（如实）

1. **技术已实现**：真正的 persistent 单 kernel + 5 次设备端 grid_barrier + 4 phase 融合，在 gfx936 上跑通真实形状且数值正确——这是"megakernel 核心形态"的完整实现。
2. **性能不及 4-launch**：3.3 ms vs 1.7 ms（慢约 2×）。原因：5 次 grid_barrier 串行化 + barrier 参与 block 数限制并行度，其开销（约 1.6 ms）超过 4 次 launch/sync（约 0.2 ms）的收益；decode 单层 1.7 ms 量级下，launch 开销本就不是瓶颈（带宽与 GEMM 才是）。
3. **论文定位**：作为"megakernel 可行性与局限性"的实证——融合形态可行但在此工作负载下不优，支持本文"优化重点是反量化消除与访存并行，而非 launch 消除"的核心论点。不宜宣称 megakernel 带来性能收益。

## 复现

```bash
cd "方案/v3/kernel"
/opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -I. /tmp/test_mega_real.hip -o /tmp/test_mega_real
HIP_VISIBLE_DEVICES=0 /tmp/test_mega_real
```

---

## 补充：仓库代码性能复测（2026-12-15）

对 `kernel/moe_megakernel.hip`（仓库内当前版本）做完整 grid 扫描基准，脚本 `/tmp/bench_megakernel.hip`，20 次均值：

| grid（block 数） | 耗时/层 |
|---:|---:|
| 32 | 5.560 ms |
| 64 | 3.316 ms |
| 96 | 3.313 ms |
| **128** | **3.301 ms（最优）** |
| 160 | 3.710 ms |
| 192 | 3.771 ms |
| 256 | 3.980 ms |

- 最优：**3.301 ms/layer**（单 kernel launch + 5 次 grid_barrier）
- 对照：`bindings_fp8` 分阶段 4-launch = 1.7 ms/layer
- 比值：**1.94×**（megakernel 慢约 2 倍）

grid 超过 128 后耗时单调上升，证实瓶颈为 grid_barrier 同步开销（参与块数越多越慢），而非计算并行度不足。结论与前次实测一致：融合形态可行但本工作负载下不占优。
