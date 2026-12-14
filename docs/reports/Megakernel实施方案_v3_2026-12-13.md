# Megakernel 后续实施方案（v3）

> 版本：2026-12-13
> 前置：基于 v3 已有资产（megakernel phase 骨架、6 个 HIP MoE kernel、V4-Flash FP8 8 卡部署、跨节点 PD 分离实测）
> 目标硬件：BW1000（gfx936，80 CU / LDS 64KB / wave64，实测）+ BW150/BW100（同 gfx936，PCIe）

---

## 0. 现状一句话

**控制面骨架 + MoE HIP kernel + PD 全链路已各自打通，三者尚未合体**：

| 资产 | 状态 | 位置 |
|---|---|---|
| megakernel phase 骨架（dispatch/gemm1/swiglu/gemm2/combine 五 phase + KernelHooks） | ✅ 控制面完成，hook 全空 | `src/megakernel.py` |
| 6 个 HIP MoE kernel（count/plan/scatter/gemm1+swiglu/gemm2/combine） | ✅ 正确性验证通过（BF16 标量 GEMM，非 MFMA），独立运行 | `kernel/moe_kernels.hip` |
| phase/signal 设备端同步 | ❌ Python 忙等占位 | `src/types.py` |
| V4-Flash FP8 8 卡部署 + decode（transformers 路径） | ✅ 1.6 tok/s（瓶颈：expert 反量化 ~40ms/token） | `probe/load_v4_fp8_allgpu.py` |
| PD 分离（跨节点 TCP KV 传输） | ✅ 机制 + 分段数据（KV 占比 <1%） | `probe/kv_transport.py`、`pd_node_*.py` |
| attention / hc / CSA indexer 的 kernel | ❌ 未开始 | — |

decode 当前 1.6（BW1000）~2.54（BW150）tok/s，瓶颈构成：expert 反量化 ~40ms + 逐层 kernel launch + CPU 调度同步。**megakernel 的价值 = 三者一起消除。**

---

## 1. 总体路线（五阶段，串行推进）

```
阶段1  kernel 接入骨架：6 个 HIP kernel 挂进 megakernel.py hooks，GLM-4.7-Flash decode 端到端
阶段2  kernel 升级：MFMA 矩阵核 + FP8 反量化内嵌 + phase signal 设备端原子同步 + 单 kernel 融合
阶段3  V4-Flash 专属难点：hc 流混合、CSA indexer、grouped expert FP8 路径 megakernel 化
阶段4  PD D 侧接入：KV restore → megakernel 状态注入，D 侧 decode 替换为 megakernel
阶段5  PD + megakernel 全链路对标：P=transformers prefill（BW1000），D=megakernel（BW1000/BW150）
```

---

## 2. 阶段 1：kernel 接入骨架（打通五 phase）

**目标**：`KernelHooks` 六个槽位全部换成真实 HIP kernel 调用，`launch()` 返回真实分段耗时。

**工作项**：

| # | 工作项 | 内容 | 验收标准 |
|---|---|---|---|
| 1.1 | bindings 修复 | 解决 `moe_bindings.hip` 的已知问题（§4），重建 torch extension | `import` 成功，6 kernel 可从 Python 调用 |
| 1.2 | 张量布局对齐 | v3 骨架的 hidden/Act/Rout/eoff/cursor 内存布局与 kernel 期望对齐（H=4096 或 2048 两套 shape） | 单测通过 |
| 1.3 | hooks 接入 | `KernelHooks.dispatch/gemm1/swiglu/gemm2/combine` 指向 kernel launch；`signal_set/wait` 暂保留 CPU 侧（阶段 2 设备化） | `megakernel.py` 分段耗时非 0 |
| 1.4 | 端到端 decode | GLM-4.7-Flash（47 层 MoE，已有基线 179 ms ITL）单卡 decode：transformers prefill + megakernel decode | 生成文本正确；输出 ITL 逐层分段可观测 |

**里程碑 1**：GLM-4.7-Flash decode 走通五 phase，拿到第一组 megakernel 路径的 ITL/分段数据（与 transformers 路径 179.6 ms ITL 对照）。

**预计工作量**：1–2 周。风险低（kernel 与骨架都已存在，纯集成）。

---

## 3. 阶段 2：kernel 升级（性能主战场）

当前 6 kernel 是 BF16 标量 GEMM（每线程单输出列），性能上限低。三项升级按序：

### 3.1 MFMA 矩阵核
- `moe_gemm1_swiglu_kernel` / `moe_gemm2_kernel` 换成 MFMA（`__builtin_amdgcn_mfma_f32_16x16x16_bf16` 系列），16×16×16 tile，LDS 分块流水
- 验收：GEMM1/GEMM2 单 kernel 吞吐 ≥ 150 TFLOPS/卡（对照 transformers 路径 GEMM 实测 307 TFLOPS 的 50%——megakernel 省 launch 后净收益为正即可）
- 风险：gfx936 MFMA 指令集覆盖待确认（`moc-hipcc` 支持矩阵查证，1 天）

### 3.2 FP8 反量化内嵌
- expert 权重常驻 FP8（E4M3 per-channel scale），GEMM1/GEMM2 的 LDS 加载阶段内嵌 `bf16/fp8 → f32` 反量化（消除当前 transformers 路径的 40ms/token 独立反量化）
- 显存收益：43 层权重 264 GB FP8 常驻（已验证可行），反量化临时零拷贝
- 验收：MoE kernel 路径下 V4-Flash decode 单层耗时 ≤ transformers 路径的 1/3

### 3.3 phase signal 设备端化 + 单 kernel 融合
- `PhaseSignal` 换成设备端原子（`__atomic_*` / `s_memtime` + memory order），替代 Python 忙等
- 6 kernel 融合为 1 个 persistent megakernel：grid 常驻、phase 间信号交接、避免 6 次 launch + 中间写回 HBM（Act/Rout 留 LDS/scratch）
- 验收：单 token decode 全 43 层耗时中，kernel launch + HBM 往返占比 <10%（对照 transformers 路径的 >50%）

**里程碑 2**：单 token MoE decode（43 层）在 megakernel 路径下 ≤ 150 ms/层均值 → 32B 级模型 decode ≥ 8 tok/s（单请求，BW1000）。

**预计工作量**：3–4 周。风险中（MFMA 支持与 persistent kernel 的寄存器压力是主要不确定性）。

---

## 4. 阶段 3：V4-Flash 专属难点

V4 与 GLM-4.7 的架构差异，三项需要 megakernel 化：

| 难点 | 现状 | megakernel 方案 |
|---|---|---|
| **hc hyper-connections**（hc_mult=4，每层 attn/ffn 两组 fn/base/scale + Sinkhorn 20 iters） | transformers eager 实现，占 decode 单层耗时可观 | hc_pre/hc_post 作为 GEMM 前后的小 kernel phase（4×4096 投影 + sinkhorn 迭代内嵌）；scale/base 常驻 LDS |
| **CSA indexer**（compress 层 lightning indexer + 块选择） | transformers eager，compress 层与普通层交替 | indexer 的 Q/K 投影与 topk 选择并入 phase 1 前置；压缩 KV 的分块调度按 compress_ratios 表驱动 |
| **grouped expert FP8**（256 experts，per-channel scale） | 反量化独立步骤（40ms） | 3.2 已覆盖；grouped 路径复用已有 scatter/plan kernel（count/plan/scatter 三 kernel 已验证正确） |

**验收标准（阶段 3）**：V4-Flash 43 层在 megakernel 路径下 decode 输出与 transformers 路径逐 token 一致（greedy 对齐），单请求 decode ≥ 5 tok/s（BW1000）。

**预计工作量**：3–5 周。风险高（hc/CSA 是 V4 独有结构，无现成 kernel 参考；DeepSeek 开源 megakernel 只覆盖 V3.2 架构）。

---

## 5. 阶段 4：PD D 侧接入

**改动最小的一环**——传输层与 restore 已验证，只做状态注入：

| 工作项 | 内容 |
|---|---|
| KV 布局转换 | `kv_transport.py` 的字段级 restore（DynamicLayer.keys/values）→ megakernel 的 KV 布局（LDS/HBM 常驻数组）；一次转换函数，注入时执行 |
| D 侧入口替换 | `pd_node_d.py` 的 decode 段：`model.generate(...)` → `megakernel.launch(initial_kv=restored, prompt_last=first_token)` |
| 轮询衔接复用 | D 加载完成 → 轮询连接 P → 接 KV → 注入 → persistent decode，机制已在 BW150/BW1000 轮次验证 |
| 流式输出 | persistent kernel 每步 decode 后写 token 环形缓冲，CPU 侧轮询读出（替代 generate 的逐步返回） |

**验收标准（阶段 4）**：PD 路径下 D 侧 decode 吞吐 ≥ 单机 megakernel 路径的 95%（KV 注入开销 <5%）。

**预计工作量**：1 周。风险低。

---

## 6. 阶段 5：全链路对标与报告

| 指标 | transformers 路径（已实测） | megakernel 目标 |
|---|---:|---:|
| D decode（单请求，V4-Flash） | 1.69（BW1000）/ 2.54（BW150） tok/s | **≥ 8 tok/s** |
| D decode（batch 并发） | 未测（transformers 单请求） | megakernel 常驻特性天然适合 batch，目标 4× 单请求 |
| KV 跨节点传输占比 | <1% | <1%（不变） |
| TTFT | prefill 不变（transformers，204 tok/s@2048） | 不变 |

产出：异构 PD + megakernel 全链路性能报告（对照本周的 transformers 路径报告）。

---

## 7. 风险与依赖

| 风险 | 等级 | 缓解 |
|---|---|---|
| gfx936 persistent kernel 支撑（grid 同步、寄存器压力、最长占用时间） | **高** | 阶段 2 最先探明（1 个探针 kernel：43 层深度循环 + 原子信号）；若受限，退化为"分 phase 多 kernel + 零中间 HBM 写回"的次优融合 |
| MFMA 指令在 gfx936 的编译器支持 | 中 | moc-hipcc 查证先行（1 天） |
| V4 hc/CSA 无参考实现 | 中 | DeepSeek 开源 megakernel 仅覆盖 V3.2；hc/CSA 按本文档 §4 自行设计，逐个单元验证 |
| BW150（PCIe）persistent kernel 行为差异 | 低 | 阶段 2 完成后在 bw150-114 复测（同 gfx936，预期一致） |
| 113/118（真 BW150 卡）无凭证 | 信息缺失 | 与许志聪协调；不影响主线（114 已可覆盖 BW150 验证） |

## 8. 资源与人力

- 硬件：bw68（BW1000×8，P/主开发）、bw67 或 bw150-114（D/对标）、bw150-111（BW100 对照，4 卡空闲）
- 环境现成：bw68 容器（torch 2.11 + transformers 5.20 + V4-Flash 加载器）、bw150-114 容器 vllm-lyh-zyh（torch 2.13 + transformers 5.19）、脚本全套可复用
- 每轮实验后即时清理进程/容器（本周教训）

## 9. 时间线汇总

| 阶段 | 内容 | 预计 | 里程碑 |
|---|---|---|---|
| 1 | kernel 接入骨架，GLM decode 端到端 | 1–2 周 | M1 五 phase 真实耗时数据 |
| 2 | MFMA + FP8 内嵌 + 设备信号 + 融合 | 3–4 周 | M2 32B decode ≥8 tok/s |
| 3 | V4 hc/CSA/grouped-expert megakernel 化 | 3–5 周 | M3 V4-Flash decode ≥5 tok/s 且输出对齐 |
| 4 | PD D 侧接入 | 1 周 | M4 KV 注入开销 <5% |
| 5 | 全链路对标 | 1 周 | M5 异构 PD + megakernel 报告（目标 ≥8 tok/s） |

总计约 **9–13 周**；关键路径是阶段 2 的 persistent kernel 探明与阶段 3 的 hc/CSA 实现。阶段 1 可立即开始（无前置依赖）。

---

## 10. 阶段 2 查证结果与路线修正（2026-12-13 实测）

### 10.1 MFMA 与 dot2 查证（均为否定）

| 项 | 结果 | 证据 |
|---|---|---|
| MFMA 矩阵核 | ❌ **取消** | gfx936 target 无 `mai-insts` feature（`needs target feature mai-insts`，且 feature 无法强制启用）——硬件无矩阵单元 |
| dot2 指令（f16） | ❌ 编译通过但无优势 | 实测吞吐 **13.8 TFLOPS**，低于标量 FMA 的 55.3 TFLOPS（慢 4 倍） |
| dot2 指令（bf16） | ❌ 3 参签名变体存在但结论同上 | f16 已证明无优势，bf16 不再投入 |
| MFMA 相关文件 | 删除计划 | `mfma_gemm.hip` 从待办移除；`mfma_check.hip`、`dot2_check.hip` 已留存查证记录 |

### 10.2 GEMM 提速唯一路线：优化标量 FMA

- 当前：1.47 TFLOPS（朴素实现）→ 硬件 FMA 上限 55.3 TFLOPS（实测）→ 手工优化可达 20–40 TFLOPS（70% 线性度）
- 手段：LDS 分块（A/B tile 常驻 LDS，64KB 预算）+ 每线程多输出（8–16 f32 累加器）+ 循环展开 + 向量化全局读
- 对 gemm1（decode 单 token：6 路由 × [2560,4096] ≈ 0.42 GFLOP）：30 TFLOPS → 14 μs/层

### 10.3 decode 性能天花板重估（带宽推演）

- 每 token 全层读取量：激活专家权重 6/256 × 274 GB ≈ **6.4 GB** + KV/激活
- 1.34 TB/s（实测 D2D）→ **理论 decode 上限 ≈ 200 tok/s**
- megakernel 目标 8 tok/s 为天花板的 4%——**保守可达**；真正的工程目标应该是“消除反量化与 launch 开销后逼近 50–100 tok/s”

### 10.4 阶段 2 修订后的工作项

1. ~~MFMA~~ → **优化标量 FMA GEMM**（LDS 分块，目标 ≥20 TFLOPS）
2. FP8 反量化内嵌（不变）
3. phase signal 设备端化（不变，grid_barrier 范式已在探针验证）
4. 单 kernel 融合（不变；探针 3 的 43×5 phase 结构即模板）
