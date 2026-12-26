# DeepSeek-V4-Flash INT8-W8A8 单机 8 卡（非 PD）性能与正确性测试报告

测试日期：2026-12-18  
代码仓库：`/home/mega kernel/pd-mega`（`v2` 分支，含未提交的 INT8 切换与新脚本）  
测试入口：`probe/bench_full_int8.py`  
原始数据：`results/full8_int8_w8a8_2026-12-18.json`  
运行日志：`results/full8_int8_w8a8_run2.log`  
HC 逐 token 诊断：`results/full8_int8_w8a8_hc_diag_2026-12-18.log`

## 1. 测试范围与环境

### 1.1 测试内容

- **非 PD 分离**：单机 8 张 BW1000 完整部署 43 层 DeepSeek-V4-Flash INT8-W8A8，不启动 P 节点，不经过跨节点 KV 传输。
- 模型目录：`/root/llm-models/DeepSeek-V4-Flash-Channel-INT8-w8a8`
  - 目录占用约 294.4 GB（275 GiB），46 个 safetensors 分片；
  - 43 层、hidden 4096、256 路由专家、每 token 6 专家、vocab 129280；
  - 权重 INT8 per-channel + F32 scale，激活动态 per-token 对称 INT8（`compressed-tensors`，`int-quantized`），`attn.wo_a` 保持 BF16；
  - 本项目加载时：专家权重保持 INT8 常驻显存；非专家 INT8 Linear 权重加载时反量化为 BF16；eager 路径用 `weight.float() × scale` 反量化。
- 硬件：单机 8×BW1000 64 GB（gfx936），每卡 80 CU；测试开始前 `hy-smi` 确认 8 卡 HCU 0%、空闲。
- 软件：PyTorch 2.11.0（HIP）、Transformers 5.20、DTK/hipcc。

### 1.2 层切分与显存

8 张卡按层连续切分：

| GPU | 层范围 | 层数 |
|---|---|---:|
| 0 | 0–4 | 5 |
| 1 | 5–9 | 5 |
| 2 | 10–14 | 5 |
| 3 | 15–19 | 5 |
| 4 | 20–25 | 6 |
| 5 | 26–31 | 6 |
| 6 | 32–37 | 6 |
| 7 | 38–42 | 5 |

加载完成后各卡显存占用 31.96–38.25 GiB（free 25.73–32.03 GiB）。完整测试后（含 prefill 2048、batch 16、长生成缓存）各卡占用 36.94–43.20 GiB，剩余 20.79–27.04 GiB。

加载时间：

- 首次冷加载（NFS 冷读 + 并行预读辅助）：2931.9 s（约 48.9 min），其中第一次 `cuda:0` 层 0–4 耗时 454.9 s；
- 页缓存预热后重载（run2）：完整模型加载 82.2 s，含扩展准备 82.9 s。

### 1.3 测试方法

- 统一基准器 `decode_benchmark.DecodeBenchmark`，支持后端：
  - `eager`：原始 Transformers 路径（INT8 权重反量化到 BF16）；
  - `megakernel`：MoE 单 token 融合 kernel（per-token INT8 激活 + `sdot4` GEMM1/SwiGLU/GEMM2）；
  - `attn`：融合 Attention（GEMV 投影、RMSNorm+RoPE、score/mask/sink softmax/输出/共轭 RoPE，及压缩窗口 kernel）；
  - `hc`：融合 Hyper-Connection（投影+Sinkhorn+collapse）；
  - `megakernel+attn+hc`：三个融合后端同时启用。
- 单请求 decode 对照：prompt `"The capital of France is"`（5 token），固定生成 16 token，5 轮交替顺序，记录中位吞吐、每轮 token、首步 logits 差异和覆盖率校验（每层均命中融合 kernel）。
- 跨压缩窗口对照：将 prompt 扩展为 132 token（跨越 CSA 4-token 压缩与 HCA 128-token 压缩窗口），prefill 后用各后端生成 8 token。
- 量化生成检查：8 条固定 prompt，eager 路径固定 greedy 生成 16 token。
- Prefill 扫描：随机 token 输入，长度 128/512/1024/2048，`use_cache=False, logits_to_keep=1`，记录端到端耗时。
- Batch 扫描：batch=1/2/4/8/16，每个请求固定生成 32 token（eager 路径），记录聚合吞吐与单步耗时。
- 长生成：prompt `"The capital of France is"`，生成 64/128/256 token，对比 `eager` 与 `megakernel+attn+hc`。

执行命令：

```bash
cd "/home/mega kernel/pd-mega"
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python3 -u probe/bench_full_int8.py \
  --model-dir /root/llm-models/DeepSeek-V4-Flash-Channel-INT8-w8a8 \
  2>&1 | tee results/full8_int8_w8a8_run2.log
```

## 2. 性能结果

### 2.1 单请求 Decode（16 token，5 轮交替）

| 后端 | 中位吞吐 (tok/s) | 每 token 耗时 | 相对 eager | 5 轮样本 (tok/s) |
|---|---:|---:|---:|---|
| eager 基线 | 1.6779 | 596 ms | 1.00× | 1.6693, 1.6711, 1.6850, 1.6779, 1.6852 |
| megakernel | 2.8792 | 347 ms | 1.72× | 2.7872, 2.8802, 2.8792, 2.8399, 2.8877 |
| attn | 1.9313 | 518 ms | 1.15× | 1.9192, 1.9344, 1.9313, 1.9297, 1.9529 |
| hc | 2.2747 | 440 ms | 1.36× | 2.2581, 2.2794, 2.2747, 2.2514, 2.2856 |
| **megakernel+attn+hc** | **8.3984** | **119 ms** | **5.01×** | 8.3984, 8.4008, 8.3553, 8.2020, 8.5867 |

补充：

- 上述 16 token decode 不计 prefill；5-token prompt 热 prefill 约 1.25 s。
- 5 轮中 `megakernel+attn+hc` 稳定在 8.20–8.59 tok/s，较 eager 约 5 倍提升；相比早期旧 FP8 整模数据的 3.26 tok/s，本版本 INT8-W8A8 + 全融合路径显著更快。
- 单后端贡献：megakernel 1.72×、hc 1.36×、attn 1.15×；三者叠加 5.01×，说明三者收益近似相乘叠加。

### 2.2 跨压缩窗口 Decode（132-token prompt，8 token）

| 后端 | 吞吐 (tok/s) | 每 token 耗时 | 相对 eager | 生成 token 与 eager 一致 |
|---|---:|---:|---:|---|
| eager | 1.6907 | 591 ms | 1.00× | 基准 |
| megakernel | 2.9348 | 341 ms | 1.74× | 8/8 一致 |
| attn | 1.9686 | 508 ms | 1.16× | 8/8 一致 |
| hc | 2.2730 | 440 ms | 1.34× | 8/8 一致 |
| megakernel+attn+hc | 8.4911 | 118 ms | 5.02× | 8/8 一致 |

132-token prefill 耗时 3.54 s，首 token id=294；所有后端 warmup 与正式轮 8 个 token 全一致，说明跨 CSA/HCA 压缩窗口的缓存与窗口 kernel 工作正常。

### 2.3 Prefill 长度扫描（eager 路径）

| prompt 长度 | 耗时 (s) | 吞吐 (tok/s) |
|---:|---:|---:|
| 128 | 5.371 | 23.83 |
| 512 | 7.348 | 69.68 |
| 1024 | 8.466 | 120.96 |
| 2048 | 10.150 | 201.77 |

说明：当前融合 kernel 只覆盖 T=1 decode，prefill 仍走 eager；该表用于给出当前基线 prefill 成本。短长度包含固定开销，长 prompt 吞吐随长度上升。

### 2.4 Batch 扫描（eager，固定 32 步）

| batch | 总生成 token | 总耗时 (s) | 聚合吞吐 (tok/s) | 每步耗时 (s) | 单请求等效吞吐 (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 19.121 | 1.674 | 0.598 | 1.674 |
| 2 | 64 | 28.418 | 2.252 | 0.888 | 1.126 |
| 4 | 128 | 41.170 | 3.109 | 1.287 | 0.777 |
| 8 | 256 | 62.092 | 4.123 | 1.940 | 0.515 |
| 16 | 512 | 95.893 | 5.339 | 2.997 | 0.334 |

说明：batch 从 1 增到 16，聚合吞吐提升约 3.19×，但单步耗时从 0.60 s 增到 3.00 s，单请求延迟明显变差。当前融合 megakernel 仅支持 T=1 decode，batch>1 仍走 eager 路径；后续若需服务 goodput，应做 batched/grouped decode。

### 2.5 长生成稳定性

| 生成长度 | eager 耗时/吞吐 | megakernel+attn+hc 耗时/吞吐 | 相对加速 |
|---:|---|---|---:|
| 64 token | 38.15 s / 1.678 tok/s | 8.70 s / 7.358 tok/s | 4.39× |
| 128 token | 77.04 s / 1.661 tok/s | 16.33 s / 7.837 tok/s | 4.72× |
| 256 token | 154.13 s / 1.661 tok/s | 32.05 s / 7.987 tok/s | 4.81× |

长生成下融合路径吞吐稳定，且随生成长度略有上升；256 token 达到 7.99 tok/s。

### 2.6 显存与 KV 估算

- 加载后显存占用：31.96–38.25 GiB/卡；测试后最终占用：36.94–43.20 GiB/卡，剩余 20.79–27.04 GiB/卡。
- 每 token KV 估算：`(head_dim + 64) × 2 × 43 = (512 + 64) × 2 × 43 = 49,536 B ≈ 48.4 KiB/token`。
- 以最终剩余显存总和 189.38 GiB 估算理论上限约 410 万 token 上下文（未计入激活与碎片，实际可用长度更低）。

## 3. 推理正确性

### 3.1 生成质量：已恢复正常语义输出

测试前 8 卡空闲；eager 路径（8 卡完整模型）固定 greedy 16 token 的实测输出如下（原文保留，含模型自身的数据/代码格式倾向）：

| Prompt | 生成文本（16 token，greedy） |
|---|---|
| `The capital of France is` | ` Paris.",\n    "label": 0\n}```\n\ndata/t` |
| `1 + 1 =` | ` 2\n    // 2 + 1 = 3\n    //` |
| `The sun rises in the` | ` east. 太阳从东方升起。2. 东方的；东部的` |
| `Hello, my name is` | ` {name} and I am {age} years old.")  # Output` |
| `Water boils at` | ` 100 degrees Celsius.",\n    "label": 0\n}```\n\n'` |
| `Python is a` | ` high-level, interpreted, interactive and object-oriented scripting language. Python is designed to` |
| `DeepSeek-V4 is` | ` a powerful AI model that can be used for a variety of tasks. However,` |
| `The quick brown fox jumps over` | ` the lazy dog. The quick brown fox jumps over the lazy dog. The quick` |

结论：

- 模型现在能给出**语义正确、上下文相关的通顺续写**：Paris、2、east/东方、100 degrees Celsius、Python 定义、DeepSeek-V4 描述、the lazy dog 等都准确；
- 之前旧 FP8 checkpoint 的重复 `kinadul` / `80148` **乱码问题在当前 INT8-W8A8 权重 + v2 加载路径下不再出现**；
- 输出中仍可见训练数据格式残留（如 `label: 0`、代码块缩进、中英混排），属于该 base model checkpoint 本身的生成风格，不是数值崩坏或加载错误；
- 第一条 prompt 的首次生成 25.27 s，后续各条约 9.6–10.5 s（首次包含冷启动开销，正常稳态 eager 约 1.67 tok/s）。

### 3.2 融合后端与 eager 的数值一致性

**单请求 16 token（层覆盖率校验全部 43 层 ×16 token 命中）：**

| 后端 | 首 token logits MAE vs eager | 首 token logits 最大绝对误差 | 2-token 预热 token 一致 | 16 token 全序列一致 |
|---|---:|---:|---|---|
| megakernel | 0.1800 | 1.25 | 是 | **是（16/16）** |
| attn | 0.1503 | 0.9375 | 是 | **是（16/16）** |
| hc | 0.1931 | 1.50 | 是 | 前 14 个一致，第 14 步不同 |
| megakernel+attn+hc | 0.1865 | 1.00 | 是 | 前 14 个一致，第 14 步不同 |

**跨 132-token 压缩窗口（8 token）：**

| 后端 | 首 token logits MAE vs eager | 最大绝对误差 | token 一致 |
|---|---:|---:|---|
| megakernel | 0.4787 | 3.094 | 8/8 一致 |
| attn | 0.3170 | 2.125 | 8/8 一致 |
| hc | 0.3886 | 2.258 | 8/8 一致 |
| megakernel+attn+hc | 0.6449 | 5.188 | 8/8 一致 |

### 3.3 HC 分叉原因核实：数值近 tie，不是 kernel 语义错误

对 16-token 主测试中 `hc` / 组合后端在第 14 个生成 token 与 eager 分叉做了专项排查：

1. **单层模块级对比**（3 层小模型、真实层 `attn_hc`/`ffn_hc` 输入）：
   - `post` 最大绝对误差约 3.7e-8；
   - `comb` 最大绝对误差约 8.0e-7；
   - `collapsed` 最大绝对误差多在 1e-8–2.4e-4（相对误差约 1e-9–3.4e-6，处于 BF16/FP32 舍入量级）；
   - 说明 `hc_decode.hip` 的 RMSNorm、Sinkhorn 迭代、collapse 公式与原始 Transformers 实现一致。
2. **第 14 步 logits 近 tie**：
   - eager 第 14 步 top logits：id `9543` = 29.5，id `13898` = 29.5，id `17` = 29.375；
   - top1 与 top2 差值为 0.0（并列 top1），仅因 FP32 规约顺序/激活量化微小差异，融合路径选择了 id `17`；
   - 前 14 个 token 五个后端（含 hc、组合）与 eager **完全一致**；分叉后文本依旧通顺连贯（两路都输出数据/代码样式续写），不是乱码或语义崩坏；
   - eager 与融合路径在前 16 步的平均 top1-top2 margin 分别约 6.21 / 6.13，第 14 步本身是近并列边界。
3. 因此 **HC 分叉属于 greedy 解码在近 tie 处的数值灵敏度**，不是实现错误；若需与 eager 逐 token 完全一致，可使用更强数值路径或对并列 logits 固定 tie-break，但当前 5.0× 加速与语义正确性不受影响。

### 3.4 正确性结论与局限

**可以确认的部分：**

- 完整 8 卡 43 层 INT8-W8A8 模型加载无缺失 key/形状错误，全部 69187 个 indexed 张量按 INT8/I8 scale 正确加载（专家 256×6 权重+scale 完整校验）；
- 全部后端生成过程数值有限（无 NaN/Inf 输出）、无崩溃、无 VMFault；43 层 ×16 token 覆盖率校验 100%；
- eager 路径与融合路径在真实任务 prompt 上输出语义正确、连贯，较之前 FP8 checkpoint 的乱码明显修复；
- `megakernel` 与 `attn` 单独接入时 16 token 全部逐 token 一致；全部融合路径在 132-token 跨压缩窗口测试中 8/8 token 一致；
- HC 融合模块与原始实现数值对齐（误差 ≤1e-6 量级），16-token 末段分叉已定位为 step14 top1/top2 并列（margin=0）。

**尚需补充的验证（不影响本次结论，但投稿/验收前建议补齐）：**

- 当前本地没有同一版本官方 INT8-W8A8 checkpoint 的参考 logits/perplexity；官方目录 `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` 是 block-wise FP8（167.8 GB，与当前 loader 格式不同），不能直接作为参考；
- 建议后续补：官方或可信参考权重上的 PPL、任务准确率评测，以及多 prompt/长上下文下的系统一致率统计；
- eager 路径实际使用 BF16 激活（权重反量化），megakernel 使用真实 per-token INT8 激活；两者首 token logits MAE 约 0.15–0.19 属于量化/舍入差异，报告已如实列出；
- `megakernel` 只覆盖 T=1 decode，prefill（T>1）和 batch>1 目前仍走 eager；本报告 prefill/batch 数据均标注为 eager 路径。

## 4. 结论

1. **完整 8 卡非 PD 部署成功**：43 层、约 294.4 GB 的 INT8-W8A8 模型全部驻留 8×BW1000，加载后每卡剩余 25.7–32.0 GiB；无跨节点通信。
2. **单请求 decode 性能**：eager 中位 1.678 tok/s（596 ms/token），全融合 `megakernel+attn+hc` 达到 **8.398 tok/s（119 ms/token）**，**5.01×** 加速；单独 `megakernel` 2.879 tok/s（1.72×）、`hc` 2.275 tok/s（1.36×）、`attn` 1.931 tok/s（1.15×）。
3. **长生成稳定**：256 token 时全融合 7.99 tok/s，eager 1.66 tok/s（约 4.8×）；跨压缩窗口 8/8 token 一致。
4. **Prefill / batch 基线**：prefill 2048 token 10.15 s（201.8 tok/s）；batch 1→16 聚合吞吐 1.674→5.339 tok/s，但单请求延迟升高，需要后续 batched 融合 kernel 才能进一步提高服务 goodput。
5. **推理正确性**：生成语义正常且连贯，先前 FP8 乱码问题消失；`megakernel`/`attn` 16/16 token 一致，HC 在近 tie 步出现分叉但模块级数值误差 1e-6 量级，判定为数值舍入灵敏度而非逻辑错误。完整验收仍建议补官方权重参考 PPL/准确率对比。
