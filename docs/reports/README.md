# v3：混合异构 PD + Megakernel 推理方案（从零设计）

> 本目录为**全新设计**，不依赖任何既有代码仓、权重文件或历史实测数据。
> 所有数值均为**设计假设**，需通过本目录的验证框架实测后替换。

## 目录结构

```text
v3/
├── README.md                     # 本文件
├── 方案_v3.md                    # 架构、任务划分、协同、测算（从零）
├── src/                          # 推理代码骨架
│   ├── config.py                 # 配置与参数
│   ├── types.py                  # 数据结构
│   ├── scheduler.py              # PD 调度器
│   ├── kv_store.py               # KV cache 管理
│   ├── prefill.py                # P 端引擎
│   ├── decode.py                 # D 端引擎
│   ├── megakernel.py             # Megakernel 骨架（单 kernel 内 phase/signal）
│   ├── model.py                  # 模型适配层（DeepSeek / GLM）
│   └── server.py                 # 服务入口
└── tests/                        # 验证框架
    ├── framework.py              # 验证框架核心
    ├── test_cases.py             # 三级测试用例生成
    ├── correctness.py            # 正确性检查
    ├── ab_test.py                # A/B 测试与显著性判断
    └── run_verification.py       # 验证入口
```

## 快速开始

```bash
# 查看方案
cat "/home/mega kernel/v3/方案_v3.md"

# 运行验证框架（不依赖真实硬件，结构与接口验证）
python3 "/home/mega kernel/v3/tests/run_verification.py" --dry-run

# 运行 A/B 测试框架（需接入真实推理服务）
python3 "/home/mega kernel/v3/tests/ab_test.py" --help
```

## 设计纪律

1. 所有数值为假设，不得当作实测结论。
2. 收益 <5% 视为不显著。
3. 同卡交替 A/B，每侧 ≥5 样本。
4. 等 KV 池对照。
5. 缩小配置结果不得当全模型结论。
