# pd-mega

面向 gfx936 DCU 的 DeepSeek-V4-Flash 推理研究原型，包含 FP8 权重加载、跨节点 Prefill/Decode（PD）和单 token 融合解码。

## v2 运行路径

- **权重加载**按 safetensors 索引逐层填充张量。路由专家保留 FP8，独立输出头、输出端 Hyper-Connection 参数及各层 RoPE 都按模型配置加载。
- **PD 分离**通过 TCP 传输滑窗 KV、压缩器与索引器的状态。Decode 节点按配置直接构建缓存并恢复原始序列位置。
- **融合解码**支持 MoE Megakernel、Attention 和 Hyper-Connection（HC）单独或组合启用。MoE 路径在一个 HIP kernel 内完成单 token 的两段投影和路由加权。JIT 编译产物保存在 PyTorch 扩展缓存，可通过 `TORCH_EXTENSIONS_DIR` 指定目录。

## 从小到大验证

运行命令均以仓库根目录为起点。CPU 回归使用 PyTorch、Transformers 5.20、Accelerate 和 safetensors，无需下载模型。GPU 实验还需要 gfx936、DTK（含 hipcc）、HIP 构建的 PyTorch 和本地 DeepSeek-V4-Flash-Channel-INT8-w8a8 checkpoint。

### CPU 正确性

```bash
OMP_NUM_THREADS=1 python3 -m unittest tests.test_v2_runtime
```

三层微型 V4 模型覆盖滑窗、CSA 和 HCA。回归测试通过本地套接字交接缓存，对比首步 logits、跨压缩窗口的 5 个续写 token 和生成结束时的缓存状态。

### 单卡性能

```bash
export MODEL_DIR=/path/to/DeepSeek-V4-Flash-Channel-INT8-w8a8
HIP_VISIBLE_DEVICES=0 python3 -u probe/bench_moe_decode.py --model-dir "$MODEL_DIR"
```

默认从第 10 层读取两个互不重叠的专家集合，共 12 个专家、约 288 MiB。每个输入只路由给 6 个专家。交替测量 eager 和 Megakernel，检查 FP32 参考输出并报告延迟中位数、读取量和峰值分配显存。

| BW1000 单卡，真实权重 INT8-W8A8，单 token 单层 MoE | eager | Megakernel |
| --- | ---: | ---: |
| 5 轮，每轮每后端 20 次，延迟中位数 | 10.483 ms | 0.488 ms |
| 相对 W8A8 参考平均绝对误差 | 2.3% | 0.000002% |

此样本测得 **21.5×**，只包含路由专家计算。当前 `v4_loader`、MoE megakernel 与基准默认模型已切换为 `DeepSeek-V4-Flash-Channel-INT8-w8a8`（权重 INT8 per-channel + 激活动态 per-token INT8，INT8 dot4 + 4 次 grid barrier）。完整生成吞吐仍需要计入其他层、注意力、HC 和跨设备通信。首次编译 MoE 扩展约 48 秒，同一缓存目录重复加载会复用缓存。

压缩 kernel 的尺寸和 BF16 数值回归也可在单卡执行。覆盖 512 维 HCA、512 维 CSA 和 128 维索引器。

```bash
HIP_VISIBLE_DEVICES=0 python3 -m unittest tests.test_v2_fusion
```

### 单卡三层模型参考（Attention / HC / Compressor 改动）

只加载滑窗、CSA、HCA 各一层真实权重，单卡运行完整融合路径，作为 8 卡整模前的快速代理：

```bash
HIP_VISIBLE_DEVICES=0 python3 -u probe/bench_small_decode.py --model-dir "$MODEL_DIR" \
  --min-prompt-tokens 132 --new-tokens 16 --rounds 5 \
  --backends eager,megakernel,attn,hc,megakernel+attn+hc
```

默认取层 `0,2,3`（滑窗 + CSA + HCA）。`--min-prompt-tokens 132` 会跨越 CSA 的 4-token 与 HCA 的 128-token 压缩窗口，校验逐步 token 与首步 logits 差异；首次读取权重约 20 GB，NFS 缓存后重复加载很快。

### 完整模型与 PD 两节点

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 -u probe/bench_local_decode.py --model-dir "$MODEL_DIR" \
  --backends eager,megakernel,attn,hc,megakernel+attn+hc \
  --new-tokens 16 --rounds 5

# P 节点
python3 -u probe/pd_node_p.py --model-dir "$MODEL_DIR" --host "$P_IP" --port 9100
# D 节点
python3 -u probe/pd_node_d.py --model-dir "$MODEL_DIR" --peer-host "$P_IP" --port 9100 \
  --backends eager,megakernel+attn+hc --new-tokens 16 --rounds 5
```

PD 节点使用同一分支、同一 checkpoint 配置和索引，通过实验内网通信。v2 的缓存传输协议为 `KVX2`，需要两端同时升级。跨节点日志分别记录 prefill、传输、缓存恢复和 decode。对比测试固定生成长度，预热阶段报告首步 logits 差异，计时阶段报告实际融合调用次数和 token 一致性。

[历史实验报告](docs/reports/)和[测量数据](results/)保留了不同版本的基线与实验条件。权重加载和 KV 交接路径在 v2 中已有变更，当前分支的完整模型吞吐有待重测。

## 仓库目录

| 路径 | 内容 |
| --- | --- |
| `kernel/` | HIP kernel、PyTorch bindings 及底层实验 |
| `probe/` | 模型加载、PD 流程和性能测试入口 |
| `src/` | 调度和 KV 管理原型 |
| `tests/` | 正确性与回归验证 |
| `docs/`、`results/`、`figures/` | 实验报告、数据和图表 |

许可见 [LICENSE](LICENSE)。
