# Changelog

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
