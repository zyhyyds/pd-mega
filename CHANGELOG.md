# Changelog

## 仓库分支 v2 (2026-12-17)

- 按 checkpoint 索引加载独立输出头与 HC 参数，恢复每层的 RoPE 缓冲。支持配置模型目录。
- 更新 PD 缓存协议，恢复压缩器及索引器状态、滑动窗口和序列长度，移除 Decode 节点的占位 prefill。
- 统一本地和 PD 的 decode 对比入口，提供真实权重单卡 MoE 基准、CPU 回归与 HIP 编译缓存。
- 修复 512 维 Attention 压缩 kernel 的线程数，添加 HCA、CSA、索引器的单卡数值回归。
- 整理复现文档并删除三个已被替代的历史探针。历史报告和数据仍在原目录。

## v7 (2026-12-14)

- 基于 persistent megakernel 实测迭代论文：新增 §1.5 megakernel 相关工作（5 篇新文献）、§4.5 融合实验与负面结果
- 参考文献扩至 31 篇；摘要更新
- P3 补充实验：vLLM/SGLang 基线可用性实测、算术强度模型（2.0 vs 229 FLOP/byte）

## v6 (2026-12-14)

- 实现 `moe_megakernel.hip`：单 kernel 融合四阶段 + 5 次 grid_barrier，真实形状数值误差 0.18%
- 实测 3.31 ms/层（慢于分阶段 1.7 ms，负面结果）

## v5 (2026-12-14)

- 单位信息填入（郑州大学 450001）、GB/T 7714 参考文献规范、三线表、上标引用、A4 排版

## v1–v4 (2026-12-13)

- FP8 全 GPU 部署、跨节点 PD 分离、异构角色匹配、端到端 22× 优化
- MLA attention GEMM 化（3.7×）、persistent kernel 探针、平台约束八条经验
