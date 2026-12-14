# gfx936 persistent kernel 探针结果（megakernel 全局成败点排雷）

> 日期：2026-12-13
> 文件：`kernel/persistent_probe.hip`（编译 `/opt/dtk/bin/hipcc -O3 -o persistent_probe persistent_probe.hip`）
> 设备：BW1000（gfx936，80 CU / wave64 / LDS 64KB）

---

## 1. 结论：**gfx936 支撑 persistent megakernel，方案全局成败点已排雷 ✅**

| 探针 | 验证能力 | 结果 |
|---|---|---|
| 1 长驻留 | 单 kernel 长时计算，驱动是否 reset/超时 | ✅ OK（DCU compute-only 无 TDR 限制） |
| 2 grid barrier | atomic 自实现 barrier 多轮连续使用（1000 轮） | ✅ OK（0.002s，数据正确，无死锁） |
| 3 megakernel 主结构 | **43 层 × 5 phase = 215 个 grid barrier** 深度循环 + scratch 数据贯穿 | ✅ OK（数据演化验证通过） |
| 4 寄存器压力 | 每线程 64 个活变量 × 200K iters | ✅ OK（0.595s，无崩溃无溢出崩溃） |

megakernel 的核心结构（常驻 grid + 深度 phase 循环 + grid 级 barrier + 设备端信号）在 gfx936 上**全部可行**。阶段 2（MFMA + FP8 内嵌 + 单 kernel 融合）可以放心推进。

---

## 2. 调试过程中确认的 gfx936 关键约束与经验

| # | 发现 | 对 megakernel 的意义 |
|---|---|---|
| 1 | **越界写会踩坏相邻 hipMalloc 分配的同步变量**——barrier 死锁的真凶（表象完全类似逻辑死锁，极具迷惑性） | persistent kernel 的 scratch/缓冲分配必须严格核界；megakernel 调试时优先排查越界 |
| 2 | atomic grid barrier 正确姿势：**先重置 cnt → threadfence → 后放行 gen**；否则存在"新计数被重置"的竞态死锁 | barrier 实现的固定范式 |
| 3 | **barrier 代数必须存 shared memory**（block 统一），per-thread 局部代数会导致其他线程自旋目标错误而死锁 | barrier 状态管理范式 |
| 4 | 跨 block 全局内存读建议 volatile（防 L1 旧值）；本平台 atomic + threadfence 足够建立顺序 | phase 间数据传递规范 |
| 5 | DCU 整数模运算（%）极慢（~100 cycles/次）→ 循环内地址计算用位掩码（& (N-1)） | kernel 内地址计算规范 |
| 6 | hipcc（dcc 26.04 / clang 17）不支持 lambda auto 参数——用显式类型 | 编译兼容 |
| 7 | `/var/log/hylog/` 警告无害；`printf` 输出经管道时全缓冲（调试输出重定向到文件并 fflush） | 调试便利 |

---

## 3. 下一步（对应 Megakernel 实施方案阶段 2）

1. `persistent_probe.hip` 探针 3 的结构（43×5 phase + barrier + scratch 传递）即 megakernel 骨架模板——把模拟计算替换为真实 MoE 计算（接入 `moe_kernels.hip` 的 scatter/gemm1+swiglu/gemm2/combine 逻辑）
2. MFMA 支持查证 + `mfma_gemm.hip` 编写
3. FP8 反量化内嵌（E4M3 + per-channel scale）
4. 43 层真实 V4-Flash decode 的 persistent kernel 化
