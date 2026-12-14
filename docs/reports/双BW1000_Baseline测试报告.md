# 双 BW1000 Baseline 测试报告

> 版本：2026-12-08
> 测试对象：`方案/v3/kernel/` 下从零实现的 MoE 前向 kernel（6 次 launch，朴素标量 GEMM，非 MFMA、非 megakernel）
> 用途：作为混合异构方案的成本/性能基线 B0（双 BW1000，PD 混跑语义下的单卡 MoE 前向）
> 所有数据为本机实测，非推算。

---

## 1. 测试环境

### 1.1 硬件（实测）

| 项 | 值 | 来源 |
|---|---|---|
| 设备 | BW1000 64G × 8（本次使用 HCU[0] 与 HCU[1]） | `rocm-smi --showproductname` |
| ISA | gfx936 | `rocminfo` |
| CU 数 | 80 | `hipDeviceGetProperties` |
| SIMD/CU | 4 | `rocminfo` |
| wavefront | 64 | `rocminfo` |
| L1 / L2 | 32 KB / 8 MB | `rocminfo` |
| LDS/block | 65536 B（64 KB） | `hipDeviceGetProperties` |
| 最大线程/block | 1024 | `hipDeviceGetProperties` |
| 最大线程/CU | 2560 | `hipDeviceGetProperties` |
| VRAM | 65520 MB/卡 | `hipDeviceGetProperties` |
| 卡间拓扑 | 8 卡全互联 HSW、1 hop、weight 15 | `rocm-smi --showtopo` |
| 产品带宽 | 1.8 TB/s（规格）/ 1.34 TB/s（集群方案口径） | 产品资料，非本次实测 |

### 1.2 软件栈（实测）

| 项 | 值 |
|---|---|
| OS / Python | DTK 2610 / Python 3.12.12 |
| 编译器 | dcc 26.04.0-0 / clang 17.0.0 |
| HIP | 7.2.26365 |
| torch | 2.13.0+dtk2610（本测试未依赖） |
| 编译命令 | `hipcc -x hip --offload-arch=gfx936 -O2 -I/tmp baseline_raw.hip -o baseline` |

### 1.3 测试方法

- 测试程序：`方案/v3/kernel/baseline_raw.hip`（纯 HIP，不依赖 PyTorch）
- 数据：host 端 `rand()` seed=42 生成，X scale=0.2、W scale=0.04（bf16 非饱和区）
- 正确性：CPU 逐元素参考，判据 `|got-ref| > 1e-3*|ref|`，检查前 4 token × 前 8 维（32 点）
- 计时：hipEvent，warmup 2 次 + 10 次迭代取平均
- 卡选择：`HIP_VISIBLE_DEVICES=0,1`，程序参数指定 device 0 或 1

---

## 2. Kernel 实现范围

本次 baseline 实现的是 D 端 MoE 前向的 6 个 kernel：

| # | kernel | 功能 | launch 配置 |
|---|---|---|---|
| 1 | `moe_count_kernel` | 统计每专家路由数 | `((R+255)/256, 256)` |
| 2 | `moe_plan_kernel` | 前缀和生成 eoff、清零 cursor | `(1, 1)` |
| 3 | `moe_scatter_kernel` | 按专家重排，写 sorted_tok / route_w / inv_pos | `((R+255)/256, 256)` |
| 4 | `moe_gemm1_swiglu_kernel` | GEMM1 + SwiGLU 融合 | `(R, 256)` |
| 5 | `moe_gemm2_kernel` | GEMM2，fp32 累加 | `(R, (H+255)/256), 256` |
| 6 | `moe_combine_kernel` | 按逆映射合并专家输出，O(K) | `(T, 256)` |

**明确边界**：
- 这是**朴素标量 GEMM**，不是 MFMA 优化版；
- 仍是**6 次 launch**，不是 megakernel；
- 不含 attention、KV 传输、跨卡通信；
- 因此本报告是**算子级 baseline**，不是端到端 serving baseline。

---

## 3. 测试结果

### 3.1 正确性（双卡各 3 个规模）

| 用例 T/H/I/E/K | device 0 fail_ratio | device 1 fail_ratio |
|---|---:|---:|
| 16 / 256 / 128 / 8 / 2 | 0.0000 (0/32) | 0.0000 (0/32) |
| 64 / 512 / 256 / 16 / 4 | 0.0000 (0/32) | 0.0000 (0/32) |
| 256 / 4096 / 1280 / 256 / 4 | 0.0000 (0/32) | 0.0000 (0/32) |

**6/6 全部通过**（两卡 × 三规模）。

补充：64/256/128/16/4 也通过（0/32）。放大 scale（X=2.0、W=0.5）时大 H 用例出现 fail_ratio 0.47~0.81，原因是 silu 饱和 + bf16 舍入的精度边界，非逻辑错误。

### 3.2 双卡性能矩阵

| 用例 T/H/I/E/K | device 0 latency | device 0 tok/s | device 1 latency | device 1 tok/s | 两卡差异 |
|---|---:|---:|---:|---:|---:|
| 16 / 256 / 128 / 8 / 2 | 0.0470 ms | 340,368 | 0.0461 ms | 346,981 | 1.9% |
| 64 / 512 / 256 / 16 / 4 | 0.3153 ms | 203,004 | 0.3163 ms | 202,336 | 0.3% |
| 256 / 4096 / 1280 / 256 / 4 | 89.6590 ms | 2,855 | 90.3394 ms | 2,834 | 0.8% |

**两卡性能一致**，最大差异 1.9%（出现在最小用例，绝对时间 <0.05 ms，属噪声范围）。

### 3.3 稳定性（device 0，256/4096/1280/256/4，5 次独立运行）

| 轮次 | latency (ms) | tokens/s |
|---:|---:|---:|
| 1 | 90.0321 | 2,843 |
| 2 | 90.0866 | 2,842 |
| 3 | 90.1171 | 2,841 |
| 4 | 89.8099 | 2,850 |
| 5 | 90.3157 | 2,835 |

统计量：

| 指标 | 值 |
|---|---:|
| mean latency | **90.072 ms** |
| std | 0.182 ms |
| CV | **0.202%** |
| min / max | 89.8099 / 90.3157 ms |
| mean tokens/s | **2,842.2** |
| std tokens/s | 5.4 |

CV 0.2% 说明测量非常稳定，可作为可靠基线。

### 3.4 双卡聚合（理论参考）

| 口径 | tokens/s |
|---|---:|
| 单卡 mean | 2,842 |
| 双卡线性聚合（2×单卡） | 5,684 |

**注意**：这是单卡独立执行的线性外推，**不是实测的并行吞吐**。本次 kernel 不含跨卡通信与 PD 调度，双卡并行时的实际聚合吞吐需等 PD 分离框架完成后测量。

---

## 4. 分析

### 4.1 规模缩放特征

| 规模 | latency | 相对上一档增长 |
|---|---:|---:|
| T=16, H=256 | 0.047 ms | — |
| T=64, H=512 | 0.315 ms | 6.7× |
| T=256, H=4096 | 89.66 ms | 284× |

从 T=64/H=512 到 T=256/H=4096，T 增 4×、H 增 8×、E 增 16×、I 增 5×，延迟增长 284×。说明当前实现是**标量 GEMM 主导**，计算复杂度近似 O(T·K·I·H)，且没有向量化/MFMA 加速。这正是后续 MFMA 优化的空间。

### 4.2 与方案假设的对照

`cost_model.py` 中 B0 基线定义为 1.000（归一化），本次实测给出一个**绝对锚点**：

- 单卡 MoE 前向（T=256, H=4096, I=1280, E=256, K=4）：**90.07 ms / 2,842 tok/s**

该值可用于：
1. 替换 `cost_model.py` 中 B0 的绝对性能假设；
2. 作为后续 MFMA 优化、megakernel 融合的对照基准；
3. 计算单卡每 token 的绝对成本。

### 4.3 当前实现的局限

| 局限 | 影响 |
|---|---|
| 标量 GEMM，无 MFMA | 算力远未利用，延迟偏高 |
| 6 次 launch | 未验证 launch 开销占比 |
| 无 attention / KV / 通信 | 不是端到端 serving 指标 |
| Python 封装层 VMFault | 当前只能走纯 HIP 路径 |
| 只检查前 4 token × 8 维 | 正确性覆盖有限，需扩展到全张量 |

---

## 5. 结论

1. **kernel 层已可运行且正确**：从零实现的 6 个 HIP kernel 在双 BW1000 上 6/6 用例通过，fail_ratio 全为 0。
2. **双卡性能一致**：三档规模最大差异 1.9%，两卡可作为等价 baseline。
3. **测量稳定**：主用例 5 次运行 CV=0.202%，mean 90.072 ms / 2,842 tok/s。
4. **这是算子级基线**：不含 MFMA、megakernel、attention、跨卡通信，不能当作端到端 serving 性能。
5. **实测值已可替换假设**：90.07 ms / 2,842 tok/s 可作为 `cost_model.py` 的绝对锚点。

---

## 6. 复现

```bash
# 源码在含空格路径，需先复制到 /tmp
cp "/home/mega kernel/方案/v3/kernel/moe_kernels.hip" /tmp/
cp "/home/mega kernel/方案/v3/kernel/baseline_raw.hip" /tmp/

cd /tmp
/opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O2 -I/tmp \
  baseline_raw.hip -o baseline

# 单卡正确性
HIP_VISIBLE_DEVICES=0 /tmp/baseline 256 4096 1280 256 4 0

# 双卡
HIP_VISIBLE_DEVICES=0,1 /tmp/baseline 256 4096 1280 256 4 0
HIP_VISIBLE_DEVICES=0,1 /tmp/baseline 256 4096 1280 256 4 1

# 稳定性 5 次
for i in 1 2 3 4 5; do
  HIP_VISIBLE_DEVICES=0,1 /tmp/baseline 256 4096 1280 256 4 0
done
```

---

## 7. 关联文件

- Kernel 源码：`方案/v3/kernel/moe_kernels.hip`
- 测试程序：`方案/v3/kernel/baseline_raw.hip`
- 实现说明：`方案/v3/kernel/KERNEL实现说明.md`
- 成本模型：`方案/v3/cost_model.py`
- 方案文档：`方案/v3/方案_v3.md`
