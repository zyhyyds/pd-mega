# 文档索引

## 论文（papers/）
- `v7_*.md` — 最新版，31 篇参考文献，面向《计算机研究与发展》版式
- v1–v6 — 迭代历史，见 `../CHANGELOG.md`

## 实测报告（reports/）
按主题分组：

| 主题 | 报告 |
|---|---|
| 平台与部署 | DeepSeek_8卡可行性实测、V4-Flash_8卡部署配置与性能、vLLM_DCU_KVCache失效根因定位 |
| PD 分离 | V4-Flash_跨节点PD分离性能数据详单、PD分离性能对比_bw150与bw1000、bw1000_bw150异构PD分离性能测试报告 |
| 性能基线 | 双BW1000_Baseline测试报告、DeepSeek端到端Baseline测试报告、MoE端到端_PD分离测试报告 |
| Megakernel | Megakernel实施方案_v3、Megakernel优化成果报告、MEGAKERNEL实现说明、探针结果_gfx936、GPU_Kernel实现状态说明、P3补充实验与局限说明 |
| 问题记录 | 问题修复记录、vLLM_KV_cache修复进展 |

## 参考文献（references/）
- `文献综述_20篇.md` — 20 篇英文文献（PD 分离、异构、MoE、量化、KV）逐篇关联分析
- `00_阅读索引.md` — 21 篇 megakernel/通信方向论文速读索引（P0/P1 分级）
