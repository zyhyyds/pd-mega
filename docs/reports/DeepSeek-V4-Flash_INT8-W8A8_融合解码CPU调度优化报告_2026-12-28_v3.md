# DeepSeek-V4-Flash INT8-W8A8 融合解码与异构 PD 优化报告（v3，实验名 baseline+pd）

> 日期：2026-12-28（v3；在 2026-12-26 v2 基础上补充硬件计数器归因、GPU kernel 调优、滑窗 KV 静态缓冲、RMSNorm 融合与 MoE 块融合；实验统一命名 baseline+pd）  
> 平台：bw68，8×BW1000 64G（gfx936）  
> 模型：`DeepSeek-V4-Flash-Channel-INT8-w8a8`（43 层、256 路由专家/top-6、1 共享专家、词表 129280，约 294.4 GB）  
> 口径：prompt 5 token、固定生成 16 token（`min_new_tokens=16`）、eager 与全融合 5 轮交替取中位；全融合后端 `megakernel+attn+hc`。  
> 结论：**baseline+pd 全融合 decode 由 12-18 最初 baseline 8.398 tok/s 提升至 30.715 tok/s（3.66×，+265.7%，32.56 ms/token，18.45× eager）；相对 v2/P1 的 24.908 tok/s 再提升 +23.3%，整模 `first_logit_mae=0.1395101249217987` 保持不变。**

---

## 一、优化背景

12-24 阶段完成 mHC/RMSNorm 融合、共享专家 INT8 两级 kernel、GEMV 合并、`hc_finalize` 并行化与 MoE grid 128→640 后，bw68 全融合 decode 达到 14.472 tok/s（69.1 ms/token）。此时 profile 显示 CPU 自时间 56.77 ms 高于 GPU 39.67 ms，CPU 调度成为新瓶颈：

- 每 token 约 2227 次 kernel launch、`aten::empty/empty_strided` 合计约 1700 次；
- 压缩器每层每步 `torch.cat` 维持滑动 buffer，全模型每 token 171 次 `cat`；
- 40 层 top-k router 仍走 `F.linear`（`aten::mm`），21 层 CSA indexer（42 个压缩模块）每步重复构造 arange/where/scatter/block_bias；
- 跨卡搬运中每层都搬 `input_ids` 与整套 `position_embeddings`，产生额外 DtoD 拷贝与 stream event。

本轮目标是在不改变数值语义的前提下压缩 CPU 固定开销，使 decode 从 CPU-bound 转为 GPU-bound。

## 二、优化内容

### 2.1 P0：小算子融合与调度削减（14.472 → 17.672 tok/s）

| 优化项 | 说明 |
|---|---|
| Router 后处理融合 | 新增 `router_topk_kernel` 与 `router_post`：sqrt(softplus(bf16 logits))、BF16 舍入、bias 加、top-6 选择与权重归一化在单 kernel 内完成，直接输出 int32 indices / fp32 weights |
| 注意力 KV 分段融合 | `attention_decode_split` 支持 sliding 与 compressed 两段 KV/mask 的 online softmax，不再物理 `cat` KV 与 mask |
| 权重/索引缓存 | HC 的 f32 参数、attention sinks/kv_norm 权重、compressor norm 权重按模块缓存；`wrap_move` 改为 forward pre-hook，修复类补丁被实例 forward 绕过的问题 |
| 跨卡 memo | 共享 `position_embeddings`/`position_ids`/`attention_mask` 按设备每步只搬一次 |

### 2.2 P1：输出缓冲复用、静态压缩器缓存与 router GEMV（17.672 → 24.908 tok/s）

| 优化项 | 说明 |
|---|---|
| C++ 绑定输出复用 | `bindings_hc.hip`（HC decode/mix、rmsnorm）、`bindings_attn.hip`（gemv、qkv_norm_rope、attention_decode_split）、`bindings_mega.hip`（router_post）增加可选输出缓冲参数，保留旧签名兼容；Python 按模块/设备缓存输出缓冲 |
| 压缩器静态缓冲 | 为滚动 buffer 与压缩条目预分配静态缓冲；GEMV 直接写入压缩器行缓冲，窗口闭合时再构造 kv4/gate4，消除逐 token 的 124 次小拷贝；`reset` 清理缓存状态 |
| Indexer early-prefix 缓存 | 缓存 entry_indices、causal_threshold、early top-k indices 与 block_bias（同设备同步共享）；mask2 直接传给 kernel，去掉 `.to()` 与 scatter/where 链 |
| Router 投影 GEMV | `bindings_mega.hip` 引入 `router_gemv`（复用 `bf16_gemv_kernel`），替代 40 层 top-k router 的 `F.linear`/`aten::mm`（3 层 hash router 保留原路径）；router logits/weights/indices 缓冲复用 |
| 输出缓冲复用 | `megakernel_decode.py` 缓存 routed/shared 输出缓冲；`hc_decode.py` 缓存 mixes/post/comb/collapsed、mix 输出、norm 输出；attention 各阶段中间输出缓冲复用 |
| 无操作转换清理 | 去除已连续/已同 dtype 路径上的 `.to()`/`.contiguous()`/多余 reshape；`wrap_move` 仅搬本层所需 RoPE 分支、非 hash 层不再搬 `input_ids`、跳过 `cache_position` |

## 三、端到端性能结果

### 3.1 统一 bw68 口径端到端对比

| 版本 | eager (tok/s) | 全融合 (tok/s) | 相对 eager | 每 token 耗时 | 相对上一阶段 |
|---|---:|---:|---:|---:|---:|
| 优化前（12-18 同机旧版） | 1.678 | 8.398 | 5.01× | 119.1 ms | — |
| 12-24 融合优化后 | 1.693 | 14.472 | 8.55× | 69.1 ms | +72.3% vs 12-18 |
| P0（12-25） | 1.721 | 17.672 | 10.27× | 56.6 ms | +22.1% |
| **P1 最终（12-25）** | **1.715** | **24.908** | **14.52×** | **40.15 ms** | **+40.9% vs P0** |

- P1 5 轮全融合吞吐：24.36 / 24.80 / 24.91 / 25.25 / 25.04 tok/s（中位 24.908，无抖动轮）。
- P1 5 轮 eager：1.618 / 1.715 / 1.725 / 1.711 / 1.759 tok/s（中位 1.715）。
- 相对 12-24 基线：**+72.1%**，每 token 耗时 69.1→40.15 ms（**-41.9%**）。
- 相对 12-18 原始全融合：**2.97×（+196.6%）**。
- 中间版本（压缩器仍用逐 token 拷贝，静态缓冲已生效；5 轮含 1 轮 18.50 tok/s 节点抖动）中位 24.088 tok/s；改为 GEMV 直接写行缓冲后 24.908 tok/s（+3.4%）。

### 3.2 Profile 分项对比（bw68 单 token profile）

| 指标 | 优化前 profile | P0 | P1 最终 | P1 vs P0 |
|---|---:|---:|---:|---:|
| CPU self time | 53.18 ms | 40.47 ms | **19.30 ms** | **-52.3%** |
| GPU self time | 40.58 ms | 36.35 ms | **34.65 ms** | -4.7% |
| `hipLaunchKernel` | 2227 | 1421 | **1175** | -17.3% |
| `aten::empty` | 901 | 981 | **51** | **-94.8%** |
| `aten::empty_strided` | 828 | 404 | **60** | -85.1% |
| `aten::cat` | 233 | 171 | **47** | **-72.5%** |
| `aten::view` | 1346 | 1388 | **153** | -89.0% |
| `aten::slice` | 405 | 405 | 298 | -26.4% |
| `aten::copy_` | 539 | 115 | 81 | -29.6% |
| `hipMemcpyAsync` / DtoD memcpy | 92 | 92 | **58** | -37.0% |
| `hipStreamWaitEvent` | 114 | 114 | **72** | -36.8% |
| `hipEventRecord` | 114 | 114 | **72** | -36.8% |
| `aten::mm` 调用数 | 45 | 45 | **5** | -88.9% |
| `aten::mm` CPU self | 1.430 ms | 1.446 ms | **0.354 ms** | -75.5% |
| `aten::mm` GPU | 1.725 ms | 1.677 ms | **0.960 ms** | -42.7% |
| `aten::ge` / `where` | 42 / 27 | 42 / 27 | **8 / 6** | -81% / -78% |
| `aten::arange` / `floor_divide` | 56 / 21 | 56 / 21 | **14 / 8** | -75% / -62% |
| `aten::masked_fill` | 22 | 22 | **9** | -59% |

注：优化前 profile 为 12-24 融合优化后、P0 前的 CPU 剖析日志；P0/P1 为同一 profile 脚本。P1 的 `aten::mm` 剩余 5 次主要来自 lm_head、hc_head 与 3 层 hash router；40 层 top-k router GEMM 已改由 `router_gemv` 完成（`bf16_gemv_kernel` 调用 234→274）。

### 3.3 P1 内部收益拆分（压缩器直接写入前后）

| 指标 | P1 中间版（逐 token 拷贝） | P1 最终（GEMV 直接写行缓冲） | 变化 |
|---|---:|---:|---:|
| 全融合中位吞吐 | 24.088 tok/s | **24.908 tok/s** | +3.4% |
| CPU self time | 22.971 ms | **19.297 ms** | -16.0% |
| `aten::copy_` | 205 | **81** | -60.5% |
| `hipMemcpyAsync` / DtoD memcpy | 182 | **58** | -68.1% |
| `aten::cat` | 47 | 47 | 静态缓存已消除 |

### 3.4 P1 最终 GPU kernel 分布（34.65 ms）

| Kernel | 耗时 | 占比 | 调用次数 |
|---|---:|---:|---:|
| `bf16_gemv_kernel` | 14.143 ms | 40.8% | 274 |
| `moe_megakernel` | 8.228 ms | 23.7% | 43 |
| `hc_project_kernel` | 2.156 ms | 6.2% | 86 |
| `rmsnorm_bf16_kernel` | 1.589 ms | 4.6% | 130 |
| `shared_expert_gemm1_kernel` | 1.427 ms | 4.1% | 43 |
| `hc_finalize_kernel` | 1.218 ms | 3.5% | 86 |
| `shared_expert_gemm2_kernel` | 1.099 ms | 3.2% | 43 |
| `aten::mm`（lm_head 等） | 0.960 ms | 2.8% | 5 |
| `router_topk_kernel` | 0.647 ms | 1.9% | 40 |
| `attention_decode_kernel` | 0.597 ms | 1.7% | 43 |
| `hc_mix_kernel` | 0.414 ms | 1.2% | 86 |
| `qkv_norm_rope_kernel` | 0.212 ms | 0.6% | 43 |

结论：**CPU self 19.30 ms 已低于 GPU self 34.65 ms，瓶颈重新回到 GPU 侧**；剩余 CPU 最大项为 `hipLaunchKernel` 7.43 ms（1175 次），但已不再主导端到端耗时。

## 四、正确性验证

### 4.1 整模 bw68（43 层真实权重）

- `same_warmup_tokens=true`，首 token logits：`first_logit_mae=0.1395101249217987`，`first_logit_max_abs=0.9375`，与 P0/优化前完全一致。
- 覆盖率校验：megakernel 688 次 / 43 层，共享专家 688 次 / 43 层，attn 688 次 / 43 层，compressor 168 次 / 42 模块，hc 1376 次 / 86 模块。
- 16 token 输出序列与 P0 融合输出逐项一致；相对 eager 仍仅有已知第 14 步 top1/top2 近 tie 分叉（eager `9543`，融合 `17`），未引入新的差异。

### 4.2 三层真实权重（层 0/2/3，sliding+CSA+HCA）

| 测试 | 结果 |
|---|---|
| 常规 16 token | `same_warmup_tokens=true`，`first_logit_mae=0.06963363289833069`、`max_abs=0.625`，融合 token 序列与优化前完全一致；辅助吞吐 173.2 → **196.7 tok/s**（+13.6%） |
| 跨 HCA 128 窗口（120 prompt + 12 生成） | HCA 窗口在生成第 8 token 闭合，CSA 多窗口压缩条目增长；`same_warmup_tokens=true`，`first_logit_mae=0.07998291403055191`、`max_abs=0.5625`，生成 12/12 token 与 eager 完全一致；compressor 7 次 / 3 模块 |
| 三层 profile | CPU self 5.409 → 4.18–5.00 ms，`aten::empty` 85→30，`aten::view` 109→30，`aten::cat` 12→6 |

### 4.3 单元测试与边界验证

- C++ 绑定复用输出：HC decode/mix、rmsnorm、gemv、qkv_norm_rope、attention_decode_split、router_post 旧/新输出逐值相等。
- 静态压缩器缓存状态机：与原始 `store_compression_weights`/`update_compressor_states`/`update_overlap_state` 连续 30 步逐值一致（含重叠状态、压缩条目增长、buffer 增长、reset 清理）；HCA/CSA 均通过。
- `router_gemv` 随机权重与 `F.linear` logits 差异 0.0、top1 一致。
- 合成三层随机模型全路径（eager + 融合）与双卡 `wrap_move` 哑模块测试通过。

## 五、风险与局限

- **测量节点**：以上端到端结论均来自 bw68（8×BW1000）单机同口径；不能直接等同于跨节点 PD 吞吐。
- **NFS 加载不稳定**：测试期间部分模型分片读取降至几 MB/s，整模加载耗时 12–26 分钟；已通过预读/重试完成最终整模测量（加载 785.8 s）。
- **GPU 成为新瓶颈**：`bf16_gemv_kernel` 14.14 ms、`moe_megakernel` 8.23 ms、`hc_project_kernel` 2.16 ms 合计约占 GPU 时间 70%，后续需转向 GPU 侧优化。
- **未闭环项**：仍缺官方 INT8-W8A8 checkpoint 的 PPL/任务准确率闭环；本轮代码尚未提交 Git；未更新论文/周报（需另存新版本）。

## 六、后续建议

1. **GPU 侧 GEMV/attention**：在 CPU 已有约 15 ms 余量的前提下，重新评估注意力 INT8-W8A8 GEMV（降低 `bf16_gemv_kernel` 14.14 ms）或调优 `bf16_gemv_kernel` 的 grid/向量化。
2. **hc_project 并行度**：当前 grid=24，GPU 2.16 ms，可评估按 K 维切分/增加 block 数。
3. **MoE 与共享专家**：`moe_megakernel` 8.23 ms、共享专家 2.53 ms 仍为 GPU 大项。
4. **PD 协同**：推进异构协同阶段 3（多 D 节点、autotune、连续 batching、流式增量扩展），并补齐 PPL/准确率闭环与 Git 提交。

## 七、复现与日志

- 整模最终日志：`results/pd_hetero_opt_2026-12-24/bw68_p1_3b.log`
- 整模中间版：`results/pd_hetero_opt_2026-12-24/bw68_p1_2.log`
- P0 最佳基线：`results/pd_hetero_opt_2026-12-24/bw68_p0_6.log`
- 优化前 profile：`results/pd_hetero_opt_2026-12-24/prof_cpu_bw68.log`
- 三层日志：`small_p1_1.log`、`small_p1_2.log`、`small_p1_window.log`、`small_p1b_window.log`
- 三层复现命令（在 `probe/` 下）：

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HIP_VISIBLE_DEVICES=0 \
python3 -u bench_small_decode.py --new-tokens 16 --rounds 2 \
  --backends eager,megakernel+attn+hc

PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HIP_VISIBLE_DEVICES=0 \
python3 -u bench_small_decode.py --min-prompt-tokens 120 --new-tokens 12 \
  --rounds 1 --backends eager,megakernel+attn+hc
```

整模测量使用 `DecodeBenchmark.compare(cache, seed, 16, 5, ...)`（`/tmp/bw68_p0.py`，5 轮交替取中位，另做单 token profiler）。

---

## 八、v2 补充：环境元数据、边界验证与失败记录（2026-12-26）

### 8.1 实验环境与版本固定

| 项目 | 值 |
|---|---|
| 节点/卡型 | bw68，8×BW1000 64G，gfx936，80 CU，L2 8MB，单卡显存 65520 MiB |
| 软件栈 | PyTorch 2.11.0，HIP 7.2.26365，Python 3.12.12，DTK-26.10-blas-nightly-1008 |
| 系统 | Ubuntu 22.04.5，内核 4.18.0-372.9.1.el8.x86_64，256 逻辑核，1.5 TiB 内存 |
| DCU 频率/功耗上限 | sclk 1500 MHz，mclk 1800 MHz；`hy-smi --showmaxpower` 800 W/卡 |
| 测量时节点负载 | load average 12.54 / 11.70 / 11.18（共享节点，非独占） |
| 模型/权重 | `/root/llm-models/DeepSeek-V4-Flash-Channel-INT8-w8a8`，43 层，256 路由专家/top-6，1 共享专家 |
| 测量口径 | prompt 5 token、固定生成 16 token、eager 与全融合 5 轮交替取中位；整模 prefill seed=11111 |
| 代码版本 | Git `v2` 分支 commit `d051a75`（`perf: INT8-W8A8 fused decode CPU dispatch and PD service optimizations`） |

### 8.2 长上下文与边界路径验证（三层真实权重）

| 测试 | 配置 | 结果 |
|---|---|---|
| 长上下文非 early indexer | 2056 token prompt + 2 token 生成（`small_p1_long_2056.log`） | `same_warmup_tokens=true`，`first_logit_mae=0.0552833266556263`、`max_abs=0.4375`，2/2 token 与 eager 一致；`compressed_len=514 > index_topk=512`，覆盖 indexer 非 early 路径与长滑动窗口 |
| 长上下文窗口闭合/扩容 | 2055 token prompt + 2 token 生成（`small_p1_long_2055.log`） | `same_warmup_tokens=true`，`first_logit_mae=0.12910138070583344`、`max_abs=1.046875`，2/2 token 一致；`compressor_calls=2`（CSA 外层 + indexer），首步同时触发 CSA 窗口闭合、压缩条目从 513 增长到 514 与 row API 写入 |
| 已有跨 HCA 窗口 | 120 token prompt + 12 token 生成 | HCA 128 窗口闭合 + CSA 多窗口；`first_logit_mae=0.07998291403055191`，12/12 token 与 eager 一致 |

说明：2056/2055 测试中三层小模型加载约 8–108 s（NFS 页缓存状态不同），prefill 约 4.6–4.7 s；吞吐数字受 2 token 短测影响，不作主指标。

### 8.3 量化分项对照（三层真实权重，真实 hidden states）

整模首 token logits 分项（同一 cache/seed，2 token 固定步）：

| 对照 | MAE | max_abs | 2 token 一致 |
|---|---:|---:|---|
| `attn+hc` vs `eager`（仅 attention/hc 融合数值差） | 0.01872415 | 0.15625000 | 是 |
| `megakernel+attn+hc` vs `attn+hc`（routed W8A8 + shared INT8 + router GEMV） | 0.06765001 | 0.50000000 | 是 |
| `megakernel+attn+hc` vs `eager`（整体） | 0.06963363 | 0.62500000 | 是 |

模块级真实 hidden states 对照（4 个 decode step）：

| 模块 | 指标 |
|---|---|
| Shared expert INT8-W8A8 vs BF16（3 层 × 4 步） | `rel_l2` 0.0126–0.0320，cos 0.99949–0.99992，MAE 0.00077–0.00596，max_abs 0.00366–0.0293 |
| Router GEMV + router_post vs 原 `F.linear` + topk（2 个 top-k router × 4 步） | logits max diff **0.0**，top-k 集合一致，各专家权重 max diff **0.0** |

结论：整体相对 eager 的 0.0696 MAE 主要来自 routed W8A8；shared INT8 贡献较小的 ~1–3% 相对误差；router GEMV 在当前测试中与原始路径逐值一致。官方 checkpoint 的 PPL/任务准确率仍未完成，需在后续用固定评测集补齐。

### 8.4 PD 服务与 chunked prefill 复测（本机双卡三层真实权重）

环境：bw68 本机 GPU0=P、GPU1=D，三层真实权重（层 0/2/3），`chunk_tokens=4`，两个长 prompt（19/18 token，各 5 chunk），D 端 backend=`megakernel+attn+hc`。

| 项目 | 结果 |
|---|---|
| P 服务 | req0 总 5.920 s（chunk1 5.589 s 含 warmup，后续 0.067–0.100 s/chunk）；req1 总 0.421 s（5 chunk，0.057–0.096 s/chunk） |
| D 服务 | restore req0 0.002 s、req1 0.001 s；decode req0 4.669 s（首次 warmup），req1 0.043 s / **185.57 tok/s** |
| 流水线重叠 | req1 的 5 个 KV chunk 全部在 req0 decode 时间窗内到达（req0 decode 446467.031–446471.700，req1 chunk 446467.121–446467.452） |
| 协议/日志 | KVX3 增量流式交接、P/D 均正常结束；日志 `service_p_small_chunk_p1.log`、`service_d_small_chunk_p1.log` |

说明：三层小模型输出文本无语言意义（层数裁剪），本测试验证 chunked prefill、KVX3 流式增量、receiver 预取和 P1 静态缓存路径；完整 8×BW1000→6×BW151 跨节点 PD 复测因当前环境无法免密登录 bw114 未执行，需在可访问远端后补测。continuous batching 尚未实现。

### 8.5 失败/回退实验记录

| 实验 | 结果 | 处理 |
|---|---|---|
| 注意力 INT8-W8A8 GEMV（逐 block 重复量化） | GPU GEMV 14.1 ms，未优于 BF16 13.74 ms | 回退 |
| 注意力 INT8-W8A8 GEMV（preq 预量化版本） | GPU total 34.29 ms（int8_gemv_preq 5.33 + quant 1.74 + BF16 4.63 = 11.70 ms），CPU 42.07 ms，kernel 1550，wall 16.678 tok/s，首 logits MAE 0.1626；当时 CPU 已主导，额外 129 次量化 launch 与数值变化带来负收益 | 完整回退至 BF16 GEMV；日志 `bw68_p0_7.log`、`bw68_p0_8.log` |

当前 CPU self 已降至 19.30 ms、低于 GPU 34.65 ms，若后续重试 INT8 GEMV，需要按单因素对照重新测端到端与精度，不能直接复用旧结论。

### 8.6 与 hcu-kb 流程对照的剩余缺口

- 尚未采集 XProf/XCompute、du-compute/hipprof 硬件计数器（HBM 带宽、VGPR/LDS/scratch、occupancy、wave）；Roofline 数字目前仅为按 copy 天花板 1.35 TB/s 的粗估。
- 尚未做 P1 各子项的单因素消融（router GEMV、输出缓冲复用、压缩器直接写、wrap_move、indexer early 缓存）；目前仅完成压缩器直接写前后拆分。
- 尚未完成官方 checkpoint PPL/任务准确率闭环、continuous batching、跨节点完整模型 P1 PD 复测。
- 后续优先级：补硬件计数器与 Roofline 归因 → GPU 侧 `bf16_gemv`（14.14 ms）、`hc_project`（2.16 ms）、`moe_megakernel`（8.23 ms）优化 → 单因素消融与算法级候选评估。

---

## 九、v3 更新：硬件计数器归因与 baseline+pd GPU/调度进一步优化（2026-12-28）

> 本版在 v2（P1 24.908 tok/s、40.15 ms/token）基础上继续推进；实验统一用 **baseline+pd** 指代。所有整模结论仍来自 bw68（8×BW1000 64G、gfx936），prompt 5、生成 16、eager 与全融合 5 轮交替取中位，后端 `megakernel+attn+hc`。

### 9.1 端到端演进与最终结果

| 版本 | eager (tok/s) | 全融合 (tok/s) | ms/token | vs eager | 相对上一阶段 |
|---|---:|---:|---:|---:|---:|
| 12-18 baseline | 1.678 | 8.398 | 119.1 | 5.01× | — |
| 12-24 融合后 | 1.693 | 14.472 | 69.1 | 8.55× | +72.3% |
| P0 | 1.721 | 17.672 | 56.6 | 10.27× | +22.1% |
| P1（v2） | 1.715 | 24.908 | 40.15 | 14.52× | +40.9% |
| **v3 baseline+pd 最终** | **1.665** | **30.715** | **32.56** | **18.45×** | **+23.3% vs P1** |

- 最终 5 轮全融合吞吐：27.47 / 28.53 / 30.71 / 30.99 / 31.68 tok/s（中位 30.715；前两轮受共享节点负载影响偏低，后三轮 30.7–31.7 tok/s）。
- 相对 12-18 最初 baseline：**3.66×（+265.7%）**，每 token 耗时 119.1→32.56 ms（**-72.7%**）。
- 相对 P1（v2）：**+23.3%**，GPU self 34.65→**23.88 ms（-31.1%）**，CPU self 19.30→**16.84 ms（-12.8%）**。
- 中间阶段：滑窗 KV 静态缓冲后 29.576 tok/s（33.81 ms）；融合 `hc_finalize`+RMSNorm 后 30.145 tok/s（33.17 ms）；MoE 块快速路径后 **30.715 tok/s（32.56 ms）**。

### 9.2 Profile 分项对比（v2 P1 → v3 最终，bw68 单 token profile）

| 指标 | v2/P1 | v3 最终 | 变化 |
|---|---:|---:|---:|
| CPU self time | 19.30 ms | **16.84 ms** | -12.8% |
| GPU self time | 34.65 ms | **23.88 ms** | **-31.1%** |
| `hipLaunchKernel` 调用 | 1175 | **1004** | -14.6% |
| `aten::cat` | 47 | **0** | -100% |
| `aten::add` | 62 | **22** | -64.5% |
| `aten::add` CPU self | 0.965 ms | **0.306 ms** | -68.3% |
| `aten::mm` 调用 | 5 | 5 | — |
| `rmsnorm_bf16` 调用 | 130 | **44** | -66.2% |
| DtoD memcpy | 58 | 58 | — |
| stream wait / event record | 72 / 72 | 72 / 72 | — |

v3 最终 GPU kernel 分布（23.88 ms）：

| Kernel | 耗时 | 调用次数 |
|---|---:|---:|
| `bf16_gemv_kernel<1,2,8>` | 9.096 ms | 274 |
| `moe_megakernel` | 7.047 ms | 43 |
| `hc_finalize_norm_kernel` | 1.333 ms | 86 |
| `aten::mm`（lm_head 等，含 Cijk 0.893 ms） | 0.983 ms | 5 |
| `shared_expert_gemm1_kernel` | 0.927 ms | 43 |
| `shared_expert_gemm2_kernel` | 0.722 ms | 43 |
| `router_topk_kernel` | 0.639 ms | 40 |
| `attention_decode_kernel` | 0.610 ms | 43 |
| `hc_project_kernel` | 0.545 ms | 86 |
| `hc_mix_kernel` | 0.415 ms | 86 |
| `rmsnorm_bf16_kernel` | 0.224 ms | 44 |
| `qkv_norm_rope_kernel` | 0.196 ms | 43 |
| Memcpy DtoD | 0.186 ms | 58 |

### 9.3 本版优化内容

| 优化项 | 实现要点 | 收益/结果 |
|---|---|---|
| **`bf16_gemv` 带宽/占用率优化** | block 256→512（8 waves/block）、循环 2× 展开预取、动态 shared memory 按 `cols*2` 分配（原固定 16KB 限制 occupancy）；保持“每 512 元素块内先求和再累加”的原顺序；`rows_per_group % 8 != 0` 回退 block 256 | 整模 14.143→**9.096 ms（-35.6%）**；PMC HBM 利用率中位 55.2%、最高 67.6%（旧版约 40%）；绑定级与旧 kernel 逐值一致 |
| **`hc_project` 并行度/预取** | 保持原 24×256 映射与求和顺序，K 循环 16× 预取展开（先批量 load 再按原顺序 FMA） | 2.156→**0.545 ms（-74.7%）**，微基准 15.8→5.4 μs/次，逐值一致 |
| **`hc_finalize` Sinkhorn** | 4×4 Sinkhorn 从 block0 串行（32 次 block barrier）改为单 wave 16 lane 寄存器 shuffle，去掉逐轮 `__syncthreads` | 1.218→**0.783 ms（-35.7%）**，与旧实现逐值一致（后续并入 `hc_finalize_norm`） |
| **`rmsnorm` 精确顺序优化** | pass1 保持原求和顺序并 8× 预取展开；pass2 按 16B 对齐向量化写回（含非对齐/非 8 倍数标量回退） | 1.589→**0.706 ms（-55.6%）**，12.4→5.4 μs/次，逐值一致 |
| **MoE megakernel 优化** | 每 block 本地量化输入到 shared（去掉 Phase0 grid barrier 与全局 xq 读写）；GEMM1/2 `sdot4` 8× 预取；grid barrier 4→3；增加单调 `phase_base`，去掉每次调用 43 次 `hipMemsetAsync`（counters 改 `torch.zeros` + phase 每次 +4） | 8.228→**7.047 ms（-14.3%）**；消除 43 次 Memset（GPU 约 0.17 ms、CPU 约 0.33 ms）；整数累加不溢出，结果精确 |
| **共享专家优化** | block 256→1024（16 waves）分摊每 block 重复输入量化，`sdot4` 8× 预取；`shared_expert_gemm2_kernel` 支持可选 residual 输入，直接计算 `bf16(routed + shared)`（匹配 PyTorch bf16 加法语义） | gemm1 1.427→**0.927 ms（-35.0%）**，gemm2 1.099→**0.722 ms（-34.3%）**；融合 add 使 `aten::add` 62→22、CPU 1.01→0.31 ms |
| **滑窗 KV 静态缓冲** | 融合 attention 路径为滑窗 cache 预分配 `2×sliding_window`（256 行）静态线性 buffer；`qkv_norm_rope` 直接写入缓存行，不再 `torch.cat([keys, new])` 分配；每 128 token 摊销压缩一次；mask/cache 长度契约保持不变 | 整模 `aten::cat` 47→**0**，消除每 token 47 次分配；单步 28.993→**29.576 tok/s**（33.81 ms） |
| **`hc_finalize` + 层内 RMSNorm 融合** | 新增 `hc_finalize_norm_kernel`（grid=1、block=256），每线程处理 16 个 strided hidden 元素，一次 kernel 完成 collapse→BF16 舍入→RMSNorm 归约→写回；`fused_layer_forward` 跳过 86 次 layer norm 调用；j 循环 `#pragma unroll 1` 保证与旧两 kernel 逐值一致 | `rmsnorm` 调用 130→**44**，launch 1130→**1044**；整模 29.576→**30.145 tok/s**（33.17 ms）；数值保持 `first_logit_mae=0.1395101249217987` |
| **MoE 块快速路径** | 补丁 `DeepseekV4SparseMoeBlock.forward`（非 hash 层）：直接 router GEMV → router_post → routed megakernel → shared expert（gemm2 原地加回 routed），缓存每 block 状态与缓冲，跳过 gate/experts/shared 模块调用和 `routed + shared` Python add | launch 1044→**1004**，`aten::add` 62→22；整模 30.145→**30.715 tok/s**（32.56 ms） |

### 9.4 硬件计数器与 Roofline 归因

使用 `hipprof --pmc memory --stats` 采集小模型 decode 阶段各 kernel 的 HBM 利用率、VGPR、grid/shared 信息；bw68 D2D copy 实测天花板约 **1.296 TB/s**（64/256/512MB：1274/1296/1297 GB/s，读写合计），由 PMC 百分比反推 HBM 峰值约 1.84 TB/s。

| Kernel | 优化前 HBM 利用率 | 优化后 | 结论 |
|---|---:|---:|---|
| `bf16_gemv` | 大形状约 40.4%（744 GB/s） | 中位 **55.2%**、最高 **67.6%** | 大形状已接近 copy 天花板；小形状（router/compressor）仍 10–30%，受并行度/启动延迟限制 |
| `moe_megakernel` | 42.3% | 时间 -14.3%（本地量化+u8 预取） | 仍有带宽提升空间，主要受 grid barrier/阶段划分影响 |
| 共享专家 | 16.5–27.1%（中位 21.8%） | gemm1 -35%、gemm2 -34% | 原冗余量化与逐次加载明显；block1024+预取后改善 |
| `rmsnorm` | 0.1%（grid=1） | 2.1–2.5× | 纯延迟受限，已通过预取/向量化/融合处理 |
| `hc_project` | 12–16%（grid=24） | 15.8→5.4 μs/次 | 延迟/并行度受限；16× 预取展开已接近 launch 下限 |

粗算每 token 主要权重读取约 18 GB（attention 投影约 9.8 GB、MoE 约 6.0–6.5 GB、共享专家约 1.08 GB、lm_head 约 1.06 GB）：按 HBM 峰值 1.84 TB/s 理论下界约 10 ms，按 copy 天花板 1.30 TB/s 约 14 ms；当前 GPU 23.88 ms，仍存在带宽/同步优化空间。

### 9.5 正确性验证（最终代码）

| 测试 | 结果 |
|---|---|
| bw68 整模（43 层真实权重） | `same_warmup_tokens=true`，`first_logit_mae=0.1395101249217987`、`max_abs=0.9375`，与 baseline/P0/P1 完全一致；token 序列一致，仅保留已知第 14 步 top1/top2 近 tie 分叉；覆盖 43 层（megakernel 688、shared 688、attn 688、compressor 168/42 模块、hc 1376/86 模块） |
| 三层常规 16 token | `first_logit_mae=0.06963363289833069`、`max_abs=0.625`，token 序列与 P1 一致 |
| 三层跨 HCA 滑窗 120+12 | `same_tokens=true`（12/12），`first_logit_mae=0.07998291403055191`、`max_abs=0.5625`，与优化前一致；覆盖滑窗 buffer 压缩边界 |
| 三层长上下文 2056 token + 2 | `same_tokens=true`（2/2），`first_logit_mae=0.0552833266556263`、`max_abs=0.4375`；`compressed_len=514 > index_topk=512` 非 early indexer 路径 |
| 三层长上下文 2055 token + 2 | `same_tokens=true`（2/2），`first_logit_mae=0.12910138070583344`、`max_abs=1.046875`；首步触发 CSA 窗口闭合与压缩条目扩容 |
| 绑定/微基准 | 新旧 `bf16_gemv`、`hc_project`、`hc_finalize`、`rmsnorm`、融合 `hc_finalize_norm` 逐值对照通过；MoE/共享专家整数累加与旧实现一致；`shared_expert_decode` residual 加法与 PyTorch bf16 add 一致 |

**本版失败/回退记录与数值排查：**

- `__builtin_amdgcn_fdot2_f32_bf16` 在 gfx936 上因缺 `dot9-insts` 无法编译，放弃 dot2 指令路线。
- `hc_project` 按 K 切分到 96 blocks（4.75 μs/次）虽更快，但改变 f32 求和顺序，整模 `first_logit_mae` 0.1395→0.1735，已回退为原顺序 16× 预取（5.4 μs/次，逐值一致）。
- `hc_finalize_norm` 的 j 循环用 16× 或 2× 展开时，编译器浮点调度导致 4/86 个整模模块（iters=20）出现 1–5 个 bf16 元素 1 ULP 差异，整模 MAE 0.1395→0.1103；改为 `#pragma unroll 1` 后 4 个异常输入全部逐值一致，MAE 恢复 0.1395101249217987。
- MoE grid 640 在独立基准中发生 grid barrier 死锁，生产保持 grid cap 512。
- 注意力 INT8-W8A8 GEMV 此前因 CPU 主导与额外量化 launch 负收益已回退（见 v2 8.5）。

### 9.6 当前剩余瓶颈与下一步

- 端到端 wall 32.56 ms 中 GPU self 23.88 ms，仍有约 **8.7 ms** 主机/同步开销；手动 forward 入队约 25.5 ms、wall 约 26.8 ms，而 `generate` 约 30.8–32.6 ms/token，说明剩余开销分为两部分：
  1. 主机入队略高于 GPU（CPU self 16.84 ms，`hipLaunchKernel` 6.73 ms/1004 次，`aten::slice` 1.01 ms/382 次，`hipMemcpyAsync`/`copy_`/event 各约 0.9 ms，58 次 DtoD、72 次 event）；
  2. HF `generate` 固定开销（每 token mask 构造、logits/stopping 处理、Python 调度，约 4–5 ms）。
- GPU 大头仍是 `bf16_gemv` 9.10 ms（37.9%）与 `moe_megakernel` 7.05 ms（29.3%）。
- 建议后续优先级：① 削减 `generate`/mask 构造与 Python 模块调用开销；② 减少 `aten::slice`（滑窗缓存 view 预计算/直接传偏移）；③ 继续提升 MoE/小形状 GEMV 的 HBM 利用率；④ 评估 `q_a_norm` 43 次 launch 与 `hc_project`+`hc_finalize_norm` 合并；⑤ 补官方 PPL/准确率闭环与跨节点 PD 复测。

### 9.7 v3 日志

- 最终整模：`results/pd_hetero_opt_2026-12-24/bw68_p5_1.log`
- 中间整模：`bw68_p3_1.log`（滑窗 KV 静态缓冲）、`bw68_p4_2.log`（融合 norm + MoE phase）
- 三层：`small_p5_1.log`、`small_p5_window.log`、`small_p5_long_2056.log`、`small_p5_long_2055.log`
- 隔离/定位：`iso_p4.log`、`hc_check_p4.log`
