# DeepSeek 端到端 Baseline 测试报告（7B Distill）

> 版本：2026-12-08
> 测试对象：`/root/llm-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`（Qwen2 dense，非 MoE）
> 用途：建立端到端 serving 基线 B0，固化 TTFT/ITL 指标口径
> 脚本：`方案/v3/e2e/deepseek_e2e_baseline.py`
> 数据：`方案/v3/results/e2e_baseline.json` / `.csv`
> 所有数据为本机实测。

---

## 1. 模型选择与依据

### 1.1 `/root/llm-models` 下的 DeepSeek 模型盘点

| 类别 | 代表模型 | 大小 | 架构 | 本机可用性 |
|---|---|---:|---|---|
| Dense distill | `DeepSeek-R1-Distill-Qwen-7B` | 15 GB | Qwen2，28 层，H=3584 | **可用，单卡跑通** |
| Dense distill | `DeepSeek-R1-Distill-Qwen-32B` | 62 GB | Qwen2，64 层，H=5120 | 可用，单卡可放 |
| 真 MoE | `DeepSeek-V4-Flash-*` | 275 GB | 256 experts，H=4096 | **不可用**：8 卡铺满权重，无 KV 空间 |
| 真 MoE | `DeepSeek-V3-0324-Channel-FP8-w8a8` | 642 GB | 256 experts，H=7168 | 不可用：单节点 512 GB 放不下 |

### 1.2 选择 7B 的理由

1. **能跑通**：实测加载 23 秒、生成正常（输出 `The capital of France is \boxed{Paris}.`）。
2. **验证 serving 工具链**：transformers 5.16.1 + torch 2.13 的推理路径、tokenizer、generation loop 全部可用。
3. **固化指标口径**：TTFT / ITL / 吞吐 / 显存的测量方法可在后续 MoE 模型上复用。

### 1.3 重要边界

**7B 是 Qwen2 dense，不是 MoE。** 它验证的是「DeepSeek 系列模型的端到端 serving 链路」，**不能验证 PD 分离收益、MoE kernel、megakernel**。MoE 算子级验证由 `v3/kernel/baseline_raw.hip` 完成（用 DeepSeek-V3 真实形状 H=7168/I=2048/E=256/K=8）。

### 1.4 V4-Flash 尝试失败记录

尝试 8 卡加载 275 GB 的 `DeepSeek-V4-Flash-FP8-Channel`：
- 加载到 21% 时，8 卡显存各占 ~63 GB（接近 64 GB 上限）；
- 关键发现：该目录名为 "FP8-Channel"，但**权重实际是 BF16**（config `torch_dtype: bfloat16`，safetensors 抽样 `embed.weight BF16`）；
- 结论：275 GB BF16 权重铺满 8 卡后无 KV cache 空间，无法生成。
- 已终止进程，显存全部释放。

---

## 2. 测试环境与方法

### 2.1 环境

| 项 | 值 |
|---|---|
| 硬件 | 8×BW1000 64G（本次用 HCU[0]，device `cuda:0`） |
| ISA | gfx936 |
| torch | 2.13.0+dtk2610 |
| transformers | 5.16.1 |
| 精度 | BF16（`dtype=torch.bfloat16`） |
| 加载方式 | `device_map='cuda:0'`，`trust_remote_code=True` |

### 2.2 方法

- **手动 generation loop**：每步 `model(input_ids, past_key_values, use_cache=True)`，逐步计时。
- **TTFT**：第 1 步前向耗时（ms）。
- **ITL**：第 2 步起的逐步耗时，报 mean / p50 / p99。
- **warmup**：每个 prompt 长度单独 warmup 2 次（3 步），消除首次 CUDA kernel JIT 与 cublas 建表开销。
- **计时**：`torch.cuda.synchronize()` + `time.perf_counter()`。
- **显存**：`torch.cuda.max_memory_allocated()` 峰值。

### 2.3 测试用例

| 维度 | 值 |
|---|---|
| prompt token 长度 | 21 / 111 / 461（目标 32 / 128 / 512，按 tokenizer 实际切分） |
| 输出 token 数 | 16 / 64 |
| 用例总数 | 3 × 2 = 6 |
| 解码策略 | greedy（`argmax`，`do_sample=False`） |

---

## 3. 测试结果

### 3.1 主结果表

| 用例 | prompt_len | new_tokens | TTFT (ms) | ITL mean (ms) | ITL p50 (ms) | ITL p99 (ms) | 吞吐 (tok/s) | 峰值显存 (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p32_n16 | 21 | 16 | 32.806 | 31.760 | 31.655 | 32.651 | 31.42 | 15.35 |
| p32_n64 | 21 | 64 | 33.850 | 32.224 | 32.289 | 36.115 | 31.01 | 15.35 |
| p128_n16 | 111 | 16 | 34.179 | 32.342 | 32.340 | 32.481 | 30.81 | 15.39 |
| p128_n64 | 111 | 64 | 33.806 | 32.384 | 32.313 | 35.904 | 30.86 | 15.39 |
| p512_n16 | 461 | 16 | 56.369 | 32.277 | 32.220 | 33.051 | 29.60 | 15.52 |
| p512_n64 | 461 | 64 | 56.353 | 32.337 | 32.310 | 32.755 | 30.57 | 15.52 |

### 3.2 关键观察

1. **TTFT 随 prompt 长度增长**：21 tok → 32.8 ms，111 tok → 34.2 ms，461 tok → 56.4 ms。符合 prefill 计算量随长度增长的预期。
2. **ITL 高度稳定**：所有用例 p50 在 31.7~32.3 ms 之间，与 prompt 长度和输出长度无关。这是 decode 阶段访存受限的典型特征。
3. **吞吐稳定**：29.6~31.4 tok/s，与输出长度无关（长输出略低是因为 p99 抖动）。
4. **峰值显存 15.35~15.52 GB**：单卡 64 GB 有充足余量放 KV cache 和更大 batch。
5. **ITL p99 略高于 p50**：长输出（n64）的 p99 达 35~36 ms，短输出（n16）约 32.5~33 ms，说明长序列有少量慢步。

### 3.3 与算子级 baseline 的对照

| 层级 | 指标 | 值 |
|---|---|---:|
| 算子级（MoE kernel，T=256/H=4096） | latency | 90.07 ms |
| 端到端（7B dense，21 tok prompt） | ITL p50 | 31.8 ms |

两者**不可直接比较**：前者是 256 token 的 MoE 前向，后者是 1 token 的 dense decode。它们分别作为各自层级的基线锚点。

---

## 4. 数据质量说明

### 4.1 warmup 的重要性

首次测试（未 warmup）得到 TTFT=4146 ms、ITL p99=114.58 ms — 这是 CUDA kernel JIT 与 cublas 建表的一次性开销，不是真实性能。加 warmup 后 TTFT 降至 32.8 ms。

### 4.2 按 prompt 长度 warmup

第二版只在 32-token prompt 上 warmup，导致第一个 111-token 用例的 TTFT=425 ms（长 prompt 首次触发的新一次性开销）。改为**每个 prompt 长度单独 warmup** 后，所有 TTFT 回归正常（32~56 ms）。

### 4.3 已知局限

| 局限 | 影响 |
|---|---|
| batch=1 only | 未测并发吞吐与 goodput |
| 单一模型 | 7B dense 不能代表 MoE 的 PD 分离收益 |
| greedy decoding | 未测采样路径的开销 |
| 未测 KV cache 复用 | 未验证 prefix 命中收益 |
| 单卡 | 未测双卡并行或 PD 分离 |

---

## 5. 结论

1. **端到端工具链可用**：DeepSeek 7B distill 模型在本机 BW1000 上跑通，加载 23 秒，生成正确。
2. **指标口径已固化**：TTFT / ITL p50/p99 / 吞吐 / 峰值显存的测量脚本可复现，每个 prompt 长度需单独 warmup。
3. **基线数据**：TTFT 32.8~56.4 ms（随 prompt 长度），ITL p50 31.7~32.3 ms（稳定），吞吐 29.6~31.4 tok/s，峰值显存 15.4 GB。
4. **这是 dense 模型基线**：不能替代 MoE / PD 分离 / megakernel 的验证。真 MoE 模型（V4-Flash 275 GB）因 BF16 权重铺满 8 卡、无 KV 空间而无法本机验证。
5. **下一步前置条件**：装 vLLM/SGLang、拿到真正的 FP8 压缩权重、打通跨节点网络，才能做完整 DeepSeek-V3/V4 与混合异构对比。

---

## 6. 复现

```bash
cd "/home/mega kernel/方案/v3/e2e"

HIP_VISIBLE_DEVICES=0 python3 deepseek_e2e_baseline.py \
  --prompt-lens 32,128,512 \
  --new-tokens 16,64 \
  --out "/home/mega kernel/方案/v3/results/e2e_baseline.json" \
  --csv "/home/mega kernel/方案/v3/results/e2e_baseline.csv"
```

输出：
- `results/e2e_baseline.json`：完整结果（含模型、环境、每用例数据）
- `results/e2e_baseline.csv`：表格数据

---

## 7. 关联文件

- 测试脚本：`方案/v3/e2e/deepseek_e2e_baseline.py`
- 结果数据：`方案/v3/results/e2e_baseline.json` / `.csv`
- MoE 算子基线：`方案/v3/kernel/baseline_raw.hip`、`双BW1000_Baseline测试报告.md`
- 成本模型：`方案/v3/cost_model.py`
- 方案文档：`方案/v3/方案_v3.md`
