# MoE 端到端 + PD 分离测试报告（GLM-4.7-Flash）

> 版本：2026-12-08
> 模型：`/root/llm-models/ZhipuAI/GLM-4.7-Flash`（真 MoE：64 experts / top-4 / H=2048 / 47 层 / BF16 59 GB）
> 硬件：2×BW1000（HCU[0] 作 P，HCU[1] 作 D）
> 脚本：`e2e/deepseek_e2e_baseline.py`（单卡基线）、`e2e/pd_disagg_test.py`（PD 分离）
> 数据：`results/moe_glm_baseline.json/.csv`、`results/pd_disagg.json`
> 所有数据为本机实测。

---

## 1. 结论摘要

**PD 分离机制已跑通，但当前实现的性能结果为负收益**：

| 指标 | 单卡基线 | PD 分离 | 变化 |
|---|---:|---:|---:|
| TTFT（prompt 21） | 178.6 ms | 395.4 ms | **+121.4%** |
| TTFT（prompt 111） | 191.9 ms | 423.7 ms | **+120.8%** |
| ITL p50（prompt 21） | 179.6 ms | 182.7 ms | +1.7% |
| ITL p50（prompt 111） | 179.7 ms | 181.6 ms | +1.1% |

**原因**：当前 PD 实现是「P 卡 prefill → KV 序列化到 CPU → pickle 文件 → D 卡读文件 → 重建 cache → decode」。KV 传的是 BF16 全量张量，经 CPU 中转和磁盘文件，开销极大（11.8~17.9 ms 传输 + 180 ms D 首 token）。**这不是生产级 PD 分离**，只是机制验证。

**不能据此否定 PD 分离本身**——生产实现应走卡间直连（xHCL/RDMA）+ 常驻 buffer + pull-based KV，而不是文件传递。

---

## 2. 测试环境

| 项 | 值 |
|---|---|
| 硬件 | 2×BW1000 64G，gfx936，卡间 HSW 1-hop P2P |
| 模型 | GLM-4.7-Flash，59 GB BF16，48 shards |
| 架构 | `glm4_moe_lite`，64 routed experts，top-4，H=2048，moe_inter=1536，47 层 |
| 框架 | transformers 5.16.1 + torch 2.13.0+dtk2610 |
| 精度 | BF16 |
| 解码 | greedy（argmax） |

---

## 3. 测试 1：单卡 MoE 端到端基线

### 3.1 方法

- 脚本：`e2e/deepseek_e2e_baseline.py --model /root/llm-models/ZhipuAI/GLM-4.7-Flash`
- 手动 generation loop，逐 token 计时
- 每个 prompt 长度单独 warmup 2 次
- 计时：`torch.cuda.synchronize()` + `time.perf_counter()`

### 3.2 结果

| 用例 | prompt_len | new_tokens | TTFT (ms) | ITL p50 (ms) | ITL p99 (ms) | 吞吐 (tok/s) | 峰值显存 (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| p32_n16 | 21 | 16 | 178.602 | 179.609 | 181.063 | 5.57 | 59.95 |
| p128_n16 | 111 | 16 | 191.904 | 179.674 | 186.042 | 5.53 | 59.98 |

### 3.3 重要异常：生成内容无效

单卡基线的 `output_text` 字段全是换行符（`\n\n\n...`），说明 greedy decoding 在该 prompt 下生成异常。可能原因：

1. GLM-4.7-Flash 需要特定的 chat template / system prompt，直接喂裸文本生成无意义内容；
2. 模型是 MoE lite 变体，greedy 路径与采样路径行为不同。

**影响**：时延数据有效（计算确实发生了），但**生成质量未验证**。后续需用正确 chat template 重测。

---

## 4. 测试 2：PD 分离

### 4.1 架构

```text
P 进程（cuda:0）                    D 进程（cuda:1）
 加载模型（59 GB）                   加载模型（59 GB）
 prefill prompt                     
 产出 past_key_values               
                    KV 序列化 → CPU → pickle 文件
                                    读文件 → CPU KV → GPU → DynamicCache
                                    decode 16 token（逐 token 计时）
```

### 4.2 方法

- 脚本：`e2e/pd_disagg_test.py`
- 多进程 `spawn`，P/D 分别绑定 cuda:0 / cuda:1
- KV 传递：P 端导出 `DynamicCache.layers` 的 `.keys/.values` 到 CPU，pickle 写文件；D 端读文件，用 `DynamicCache.update(k, v, idx)` 重建
- 计时分段：P prefill、KV 传输、D 首 token、D 逐 token ITL

### 4.3 结果

| 用例 | P prefill (ms) | KV 传输 (ms) | D 首 token (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT e2e (ms) | 显存 P/D (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pd_p32_n16 | 203.0 | 11.8 | 180.6 | 182.7 | — | **395.4** | 60.0 / 59.9 |
| pd_p128_n16 | 218.2 | 17.9 | 187.6 | 181.6 | — | **423.7** | 60.0 / 60.0 |

TTFT e2e = P prefill + KV 传输 + D 首 token。

### 4.4 过程中修复的问题

1. **DynamicLayer 属性名**：transformers 5.x 用 `.keys/.values`（复数），不是 `.key/.value`。
2. **DynamicCache.update 签名**：需要 `layer_idx` 参数，改为 `dc.update(k, v, idx)`。
3. **主进程 queue 死锁**：P 进程异常退出后主进程一直等 queue，需先杀进程再改代码。

---

## 5. 对比分析

### 5.1 TTFT 退化 121% 的来源

| 阶段 | 耗时 | 说明 |
|---|---:|---|
| P prefill | 203~218 ms | 单独跑 prefill，比单卡 TTFT（178~192 ms）略高 |
| KV 传输 | 12~18 ms | CPU 中转 + 文件 IO，非卡间直连 |
| D 首 token | 180~188 ms | D 端收到 KV 后第一个 token，包含一次完整前向 |

**关键问题**：D 端首 token 耗时 180 ms，几乎等于一次完整 prefill。这说明 **D 端没有真正复用 P 的 KV 做增量 decode**——`DynamicCache` 重建后，模型可能没识别出 cache 已有内容，重新计算了 attention。

### 5.2 ITL 基本持平

ITL p50 从 179.6 → 182.7 ms（+1.7%），说明 D 端稳态 decode 速度正常。问题集中在首 token。

### 5.3 与方案预期的差距

方案假设 PD 分离带来 goodput +30~100%，TTFT −5~15%。本次实测**完全相反**：

- TTFT +121%（预期 −10%）
- ITL +1.7%（预期 −8%）

**这不能推翻 PD 分离的价值**，因为它测的是一个错误的工程实现：
- KV 走 CPU + 文件，不是卡间直连；
- D 端 cache 重建可能失效；
- 模型生成内容异常（chat template 问题）。

---

## 6. 结论

1. **PD 分离机制跑通**：P/D 在不同卡、各自加载模型、KV 跨进程传递、D 端能继续 decode。
2. **当前实现性能为负**：TTFT +121%、ITL +1.7%，不满足方案预期。
3. **根因是工程实现，不是机制本身**：
   - KV 经 CPU 文件传递（12~18 ms），未用 xHCL/RDMA；
   - D 端首 token 耗时 180 ms，疑似 cache 未真正复用；
   - 生成内容异常，需修正 chat template。
4. **显存**：P/D 各占 60 GB，单卡 64 GB 余量仅 4 GB，无法跑大 batch。
5. **不能据此做成本决策**：这份数据不能用于 `cost_model.py` 的 PD 收益参数，因为实现不代表生产级 PD 分离。

---

## 7. 下一步（要得到可信 PD 收益必须做）

1. **修 chat template**：用模型推荐的 chat 格式输入，确认生成内容正常。
2. **修 KV 复用**：确认 D 端 `DynamicCache` 重建后 `get_seq_length()` 正确，attention 只读最后一步。
3. **换 KV 传输方式**：用 `torch.multiprocessing` 共享显存或 xHCL peer copy，去掉 CPU/文件中转。
4. **加并发**：batch>1、多个请求流水，才能测 goodput（本次只测单请求时延）。
5. **用真正的生产框架**：vLLM/SGLang 的 PD disaggregation（当前环境缺失）。

---

## 8. 复现

```bash
cd "/home/mega kernel/方案/v3/e2e"

# 单卡基线
HIP_VISIBLE_DEVICES=0 python3 deepseek_e2e_baseline.py \
  --model /root/llm-models/ZhipuAI/GLM-4.7-Flash \
  --prompt-lens 32,128 --new-tokens 16 \
  --out "../results/moe_glm_baseline.json" \
  --csv "../results/moe_glm_baseline.csv"

# PD 分离
HIP_VISIBLE_DEVICES=0,1 python3 pd_disagg_test.py \
  --model /root/llm-models/ZhipuAI/GLM-4.7-Flash \
  --prompt-lens 32,128 --new-tokens 16 \
  --out "../results/pd_disagg.json"
```

---

## 9. 关联文件

- 脚本：`e2e/deepseek_e2e_baseline.py`、`e2e/pd_disagg_test.py`
- 数据：`results/moe_glm_baseline.json/.csv`、`results/pd_disagg.json`
- 模型清单：`MoE验证模型清单.md`
- 方案文档：`方案_v3.md`
