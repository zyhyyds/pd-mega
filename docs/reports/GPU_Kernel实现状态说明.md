# v3 GPU Kernel 实现状态技术说明

> 版本：2026-12-08
> 范围：`方案/v3/` 目录内的代码骨架
> 性质：技术说明，不涉及实现步骤

---

## 1. 结论摘要

**当前 v3 代码库不包含任何 `.hip` 或 `.cu` 源文件，也不包含任何可执行的 GPU kernel 实现。** 代码中所有涉及 GPU 计算的部分均以 Python 接口、占位逻辑或空 hook 的形式存在，尚未落到设备端 kernel。

这不是遗漏，而是 v3 从零设计时的**有意分层**：先建立与硬件无关的控制面 / 数据面骨架与验证框架，设备端 kernel 作为独立层由后续阶段按目标硬件填充。

---

## 2. 文件与代码现状

### 2.1 文件类型统计

`方案/v3/` 下现有文件中：

| 类型 | 文件 | 说明 |
|---|---|---|
| 方案文档 | `方案_v3.md`、`README.md` | 设计与假设 |
| 测算脚本 | `cost_model.py` | 纯 Python 数值计算 |
| Python 源码 | `src/*.py`（10 个文件） | 控制面与数据面骨架 |
| Python 测试 | `tests/*.py`（5 个文件） | 验证框架 |
| GPU kernel 源文件 | **无** | 无 `.hip` / `.cu` / `.cuh` |

### 2.2 关键事实

- 全库 `find ... -name '*.hip' -o -name '*.cu'` 结果为空。
- `src/megakernel.py` 中 `KernelHooks` 的 `dispatch` / `gemm1` / `swiglu` / `gemm2` / `combine` / `signal_set` / `signal_wait` 全部默认值为 `None`。
- `src/megakernel.py` 的 `launch()` 只在 hook 非 `None` 时调用，否则跳过；返回的 `dispatch_ms` / `gemm1_ms` / `gemm2_ms` / `combine_ms` 恒为 `0.0`。
- `src/prefill.py` 中 attention 与 grouped GEMM 仅有注释 `真实实现：attention + grouped GEMM，逐层写 KV`，无实际计算。
- `src/kv_store.py` 的 `pull()` 仅有注释 `真实实现：DMA / peer copy + scale 与 RoPE 分量分离搬运`，无实际传输。
- `src/types.py` 的 `PhaseSignal.wait()` 是忙等占位，不是设备端原子操作。
- `tests/run_verification.py --dry-run` 能跑通，是因为它只验证框架结构与接口，不执行任何 GPU 计算。

---

## 3. GPU 计算部分：应处位置与实际状态

下表列出当前项目中**所有涉及 GPU 计算的功能点**、其应处的代码位置、以及当前状态。

| 功能点 | 应处位置（当前代码） | 本应承担的功能 | 当前状态 |
|---|---|---|---|
| Prefill Attention | `src/prefill.py` `PrefillEngine.prefill()` | 大 M attention 计算，逐层写 KV | **仅注释**，无计算 |
| Prefill grouped GEMM | `src/prefill.py` `PrefillEngine.prefill()` | MoE FFN 的 grouped GEMM（gate/up/down） | **仅注释**，无计算 |
| D 端 dispatch/recv | `src/megakernel.py` phase 0 + `KernelHooks.dispatch` | token 分发到专家、接收 KV | **hook 为 None**，跳过 |
| D 端 GEMM1 | `src/megakernel.py` phase 1 + `KernelHooks.gemm1` | gate/up 投影 | **hook 为 None**，跳过 |
| D 端 SwiGLU | `src/megakernel.py` phase 1 + `KernelHooks.swiglu` | 激活函数，作为 GEMM1 epilogue | **hook 为 None**，跳过 |
| D 端量化 | `src/megakernel.py` phase 2（隐含） | 激活/权重低精度量化 | **无对应节点**，未实现 |
| D 端 GEMM2 | `src/megakernel.py` phase 2 + `KernelHooks.gemm2` | down 投影 | **hook 为 None**，跳过 |
| D 端 combine | `src/megakernel.py` phase 3 + `KernelHooks.combine` | 按路由权重合并专家输出 | **hook 为 None**，跳过 |
| 路由 count/plan/scatter | `src/model.py` `ModelAdapter.route()` | LDS 直方图计数、前缀和规划、token 重排 | **纯 Python 列表模拟**，无设备端实现 |
| phase/signal 同步 | `src/types.py` `PhaseSignal` + `KernelHooks.signal_set/wait` | 单 kernel 内依赖交接，替代 PDL | **Python 忙等占位**，无原子操作/内存序 |
| KV 跨实例传输 | `src/kv_store.py` `KVStore.pull()` | peer copy / DMA，scale 与 RoPE 分离搬运 | **仅返回引用**，无实际拷贝 |
| MoE kernel 配置约束检查 | `src/megakernel.py` `check_constraints()` | 检查 LDS/VGPR/scratch/wave 等硬门限 | **已实现**（纯 Python 参数检查，非 GPU 计算） |

---

## 4. 缺失原因说明

v3 缺少 kernel 实现的原因，按性质分为三类：

### 4.1 设计分层：先骨架后设备端

v3 从零开始的设计顺序是：

1. 先定义控制面（调度、KV、模型适配）与数据面接口（请求、KV handle、phase signal）；
2. 再建立验证框架（用例、正确性、A/B）；
3. 设备端 kernel 作为独立层，等目标硬件参数确定后填充。

`方案_v3.md` §6 明确写了这条路径：Step 0 闸门 → Step 1 硬件探测 → Step 2 D 端入口 → Step 3 phase/signal → Step 4 跨卡通信。当前代码处于 Step 0 之前。

### 4.2 硬件未绑定

kernel 实现强依赖目标硬件的底层细节：

- MFMA/MMAC 指令集与 fragment 映射；
- LDS 容量与 bank conflict 规则；
- 寄存器文件与 wave 占用；
- 原子操作语义与 memory scope；
- 卡间通信原语（peer copy / RDMA）能力。

v3 的硬件规格（`src/config.py` 的 `H_CARD` / `L_CARD`）标注为「设计假设，需实测替换」，在这些参数未确认前写死 kernel 会产生不可移植代码。

### 4.3 闸门保护

按方案纪律，megakernel 只有在阶段 0 闸门（persistent kernel 相对 hipGraph 收益 ≥5%）通过后才投入实现。当前闸门未跑，因此 `KernelHooks` 保持为空是**有意的门禁状态**，而非未完成遗留。

---

## 5. 是否用其他方式替代

**结论：没有用其他方式替代 GPU 计算。**

具体澄清：

| 可能的替代方式 | 是否存在 | 证据 |
|---|---|---|
| 调用现有库（如 cuBLAS/hipBLAS、DeepEP、FlashAttention） | **否** | `src/*.py` 中无任何第三方计算库 import；`KernelHooks` 为 None 时直接跳过计算 |
| 预留接口 | **是** | `KernelHooks` 是预留接口，但接口本身不执行计算 |
| Python 模拟替代 | **部分** | `ModelAdapter.route()` 用列表模拟路由，`KVStore.pull()` 返回引用；这些是控制流占位，不产生真实 GPU 结果 |
| 尚未实现 | **是（主要状态）** | attention / GEMM1 / SwiGLU / quant / GEMM2 / combine / 同步 / KV 传输全部未实现 |

需要特别说明：`tests/run_verification.py --dry-run` 输出 `correctness_pass: true`、`ab_gain: 0.1`，这些是**框架自检结果**，来自构造的常量输入（`[1.0, 2.0, 3.0]` 与 `100.0/90.0`），不代表任何模型或 kernel 的数值/性能验证。

---

## 6. 对方案结论的影响

1. **成本测算不受影响**：`cost_model.py` 是独立的参数化数值模型，输入为设计假设，不依赖 kernel 是否实现。
2. **验证框架可用但只验证结构**：dry-run 能跑通说明接口完整，但不能替代真实功能验证。
3. **所有性能数字仍是假设**：`方案_v3.md` 中的 goodput、ITL、单 token 成本等均为目标值，需 kernel 实现后通过 `tests/` 的真实模式替换。
4. **代码骨架的价值在接口契约**：`KernelHooks`、`PhaseSignal`、`KVStore`、`ModelAdapter` 定义了设备端实现的接入点，后续填充 kernel 时无需改动控制面代码。

---

## 7. 一句话结论

v3 当前是**完整的控制面骨架 + 空的设备端接口**：GPU 计算部分（attention、GEMM、SwiGLU、量化、combine、同步、KV 传输）全部缺失，既没有 `.hip`/`.cu` 源文件，也没有调用第三方库替代；只有 `KernelHooks` 预留接口与 Python 占位逻辑。这是「从零设计 + 闸门保护 + 硬件未绑定」三重原因导致的预期状态，不是实现遗漏。
