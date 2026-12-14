# 贡献指南

## 分支与提交

- `main`：稳定版本；`dev`：开发中；功能分支：`feat/<topic>`、`fix/<topic>`。
- 提交信息格式：`<type>: <subject>`（type = feat/fix/docs/test/perf/refactor）。

## 代码约定

- HIP kernel：函数命名 `_kernel` 后缀，统一使用 `__device__ __forceinline__` 辅助函数；栅障使用"先重置 cnt → fence → 放行 gen"范式；跨 phase 数组读用 `volatile`。
- Python：PEP 8；GPU 张量显式设备；workspace 由调用方持有。
- 论文：新版本放 `docs/papers/v{N}_*.md`，版本号前置；Word 版放 `论文迭代/`。

## 新增实验

- 实测数据放 `results/`（CSV/JSON，含时间戳与环境信息）；
- 报告放 `docs/reports/`，命名 `主题_YYYY-MM-DD.md`；
- 失败尝试同样记录（根因分析比成功结果更有价值）。

## 复现实验前检查

1. 显存回收：用试分配判据（进程退出后显存计数回收延迟 7–10 分钟）；
2. `hipcc --offload-arch=gfx936`；
3. 模型路径与论文一致（第三方 checkpoint 的输出质量不在评测范围）。
