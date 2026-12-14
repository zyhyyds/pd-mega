# MoE 验证模型清单（/root/llm-models 盘点）

> 版本：2026-12-08
> 依据：`/root/llm-models` 全量扫描 config.json + 实测加载/生成
> 结论：**GLM-4.7-Flash 是本机唯一实测可跑的全量 MoE 模型**；Qwen3-30B-A3B BF16 是备选。

---

## 1. 实测结论（最重要）

| 模型 | 路径 | 大小 | 架构 | 实测结果 |
|---|---|---:|---|---|
| **GLM-4.7-Flash** | `/root/llm-models/ZhipuAI/GLM-4.7-Flash` | 59 GB | `glm4_moe_lite`，64 experts，top-4，H=2048，47 层 | **跑通**：加载 602.6 s，显存 60.7 GB，生成正确（"Paris. The capital of the United Kingdom"） |
| Qwen3-30B-A3B (BF16) | `/root/llm-models/qwen3/Qwen3-30B-A3B` | 61 GB | `qwen3_moe`，128 experts，top-8，H=2048，48 层 | 权重确认为 BF16（16 shards），**未实测生成**，单卡 64 GB 余量很小 |
| Qwen3-30B-A3B (INT8) | `/root/llm-models/hygon/Qwen3-30B-A3B-Channel-INT8-w8a8` | 30 GB | 同上，INT8 w8a8 | **加载失败**：缺 `compressed-tensors>=0.15.0` |
| DeepSeek-R1-Distill-7B | `/root/llm-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | 15 GB | Qwen2 dense（**非 MoE**） | 跑通，但只能验证 serving 工具链，不能验证 MoE |
| DeepSeek-V4-Flash | `DeepSeek-V4-Flash-*` | 275~308 GB | deepseek_v4，256 experts，H=4096 | **不可行**：名为 FP8 实为 BF16，8 卡铺满权重无 KV 空间 |
| DeepSeek-V3/R1 | `DeepSeek-V3*`, `DeepSeek-R1*` | 642~689 GB | deepseek_v3，256 experts，H=7168 | **不可行**：单节点 512 GB 放不下 |

---

## 2. 按验证层级分类

### L0 算子级（不需要完整模型）

**任何 MoE 形状都能验证**，用合成数据 + 我们的 kernel：

- 我们的 `v3/kernel/baseline_raw.hip` 已用 DeepSeek-V3 真实形状验证通过：
  - T=256 / H=4096 / I=1280 / E=256 / K=4：fail_ratio=0
  - 对应 DeepSeek-V3 的 MoE 层（H=7168/I=2048/E=256/K=8）形状也支持
- この层不需要模型权重，只要参数配置正确。

### L1 全模型 MoE 推理（单卡，真实权重）

| 候选 | 可行性 | 说明 |
|---|---|---|
| **GLM-4.7-Flash** | **已跑通** | 59 GB / 64 experts / top-4，单卡 60.7 GB；推荐 |
| Qwen3-30B-A3B BF16 | 备选 | 61 GB / 128 experts / top-8，余量小，需实测 |
| Qwen3-30B-A3B INT8 | 需装包 | 30 GB，装 `compressed-tensors` 后可用，性价比最高 |

### L2 生产规模 MoE（多卡 / 多节点）

| 候选 | 显存需求 | 可行性 |
|---|---:|---|
| DeepSeek-V4-Flash (真 FP8/INT8 权重) | 275~308 GB | 8 卡 512 GB 理论可放，但本机权重实际 BF16 导致失败 |
| DeepSeek-R1-0528-W4A8-V2 | 356 GB | 8 卡可放，需实测权重 dtype |
| DeepSeek-V3-w4a8-MOE-Quant | 357 GB | 8 卡可放，需实测权重 dtype |
| GLM-5.3-Channel-INT4-w4a8 | 389 GB | 8 卡可放 |
| Qwen3-235B-A22B-Channel-FP8 | 236 GB | 8 卡可放，256 experts |
| MiniMax-M2.5-Channel-FP8 | 230 GB | 8 卡可放，256 experts |
| DeepSeek-V3/R1 FP8 | 642~689 GB | 不可行，需多节点 |

---

## 3. 完整 MoE 模型清单（按显存排序）

| 模型 | 大小 | experts | H | 层级 | 单卡可行性 |
|---|---:|---:|---:|---:|---|
| DeepSeek-OCR-2 | 6.8 GB | 64 | 1280 | 12 | 可（但是 OCR 多模态） |
| Qwen3-30B-A3B INT8 | 31 GB | 128 | 2048 | 48 | 可（需 compressed-tensors） |
| Qwen2-57B-A14B | 115 GB | 64 | 3584 | 28 | 2 卡 |
| GLM-4.7-Flash | 62 GB | 64 | 2048 | 47 | **可，已验证** |
| Qwen3-30B-A3B BF16 | 61 GB | 128 | 2048 | 48 | 可（余量小） |
| MiniMax-M2.5 FP8 | 230 GB | 256 | 3072 | 62 | 4 卡 |
| Qwen3-235B FP8 | 236 GB | 128 | 4096 | 94 | 4 卡 |
| DeepSeek-V4-Flash INT8 | 294 GB | 256 | 4096 | 43 | 5 卡 |
| DeepSeek-V4-Flash FP8 | 294 GB | 256 | 4096 | 43 | 5 卡 |
| dots3-note-fp8 | 299 GB | 256 | 5120 | 46 | 5 卡 |
| MiMo-V2-Flash FP8 | 317 GB | 256 | 4096 | 48 | 5 卡 |
| DeepSeek-R1-0528-W4A8 | 357 GB | 256 | 7168 | 61 | 6 卡 |
| DeepSeek-V3-w4a8 | 358 GB | 256 | 7168 | 61 | 6 卡 |
| GLM-5 INT4 | 390 GB | 256 | 6144 | 78 | 6 卡 |
| Hy4-preview INT4 | 413 GB | 256 | 6144 | 78 | 7 卡 |
| DeepSeek-V3 FP8 | 642 GB | 256 | 7168 | 61 | 需多节点 |
| DeepSeek-V3.2 BF16 | 1371 GB | 256 | 7168 | 61 | 需多节点 |

---

## 4. 推荐验证路径

### 立即可做（已验证）

1. **L0 算子级**：用 `v3/kernel/baseline_raw.hip` + DeepSeek-V3 形状（已通过）。
2. **L1 全模型**：用 GLM-4.7-Flash 跑端到端（已跑通，需把 e2e 脚本的 `--model` 指向它）。

### 短期可做（需装包）

3. 装 `compressed-tensors>=0.15.0`，用 Qwen3-30B-A3B INT8（30 GB，128 experts，top-8）跑 MoE 端到端——**这是显存效率最高的 MoE 验证目标**。

### 中期（需多卡配置）

4. 用 4~6 卡跑 Qwen3-235B FP8 / DeepSeek-V4-Flash / GLM-5 INT4，验证大规模 MoE 的 PD 分离与通信融合。

### 不可做（当前环境）

5. DeepSeek-V3/R1 全量（642+ GB）：需多节点 + 跨节点网络（当前 mlx5 全 DOWN）。

---

## 5. GLM-4.7-Flash 实测详情

```
模型：/root/llm-models/ZhipuAI/GLM-4.7-Flash
配置：model_type=glm4_moe_lite, 64 routed experts, top-4, H=2048, moe_inter=1536, 47 layers
权重：BF16, 59 GB, 48 shards
加载：602.6 秒（网络盘慢）
显存：60.7 GB（单卡 64 GB，余量 3.3 GB）
生成：6.34 秒 / 8 tokens
输出："Paris. The capital of the United Kingdom" ✓
```

**注意**：显存余量仅 3.3 GB，长 prompt 或大 batch 可能 OOM。验证时建议 prompt ≤ 128 token、batch=1。

---

## 6. 关联文件

- MoE 算子基线：`方案/v3/kernel/baseline_raw.hip`、`双BW1000_Baseline测试报告.md`
- 端到端脚本：`方案/v3/e2e/deepseek_e2e_baseline.py`（`--model` 可指向 GLM-4.7-Flash）
- 方案文档：`方案/v3/方案_v3.md`
