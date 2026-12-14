# pd-mega

**面向国产 DCU（gfx936）的大模型推理系统优化：FP8 全 GPU 部署、跨节点 PD 分离、异构角色匹配与 Megakernel 推理优化。**

> 模型：DeepSeek-V4-Flash（43 层 MoE，256 专家，274 GB FP8 权重，MLA 注意力）
> 硬件：8×BW1000（OAM，gfx936，64 GB HBM2e）+ BW150 异构节点（同架构低算力档）
> 状态：研究原型（research prototype）；代码与数据来自实测，论文见 `docs/papers/`。

## 核心结果

| 项目 | 基线 | 优化后 | 提升 |
|---|---:|---:|---:|
| FP8 全 GPU 部署 | BF16 反量化 529.6 GB（放不下） | 274 GB FP8 常驻，82 s 加载 | 可行 |
| 跨节点 PD 分离 | 同构 decode 1.69 tok/s | **异构（P=BW1000/D=BW150）2.54 tok/s** | **+50%** |
| MoE 单层（真实权重 decode） | 6.4 ms | 1.7 ms | **3.8×** |
| MLA attention 单层 | 0.325 ms | 0.087 ms | **3.7×** |
| **端到端贪心解码** | 0.51 tok/s | **11.45 tok/s** | **22×** |
| Persistent megakernel（单 kernel 融合） | 分阶段 1.7 ms | 3.31 ms（数值正确，融合不占优） | 负面结果 |

## 架构

```
┌─────────────────────────────────────────────────┐
│ 算子层  MoE FP8 读时解压 GEMM / MLA attention GEMM │
│         persistent megakernel（已验证，见下）        │
├─────────────────────────────────────────────────┤
│ 系统层  PD 分离：P=BW1000 → 字段级 KV/TCP → D=BW150 │
│         按阶段瓶颈匹配硬件角色                       │
├─────────────────────────────────────────────────┤
│ 部署层  43 层 FP8 全 GPU 驻留 / HIP context 预热      │
│         逐 shard 加载 / 权重逐键对齐                 │
└─────────────────────────────────────────────────┘
```

### gfx936 平台约束（决定了软件路线）

- **MFMA 矩阵单元不可用**（target feature `mai-insts` 缺失），dot2 指令实测 13.8 TFLOPS 低于标量 FMA 55.3 TFLOPS
- **FP8 硬件转换指令不可用** → E4M3 软件位构造解压 + 次正规精确查表
- 节点间仅管理网 TCP，无 RDMA → KV 字段级序列化，传输开销 <1%
- HIP 新设备上下文惰性初始化 → 小张量预热规避（伪装成 OOM/invalid ordinal 的缺陷）

## 目录结构

```
pd-mega/
├── README.md              # 本文件
├── docs/
│   ├── papers/            # 论文 v1–v7（Markdown，含 Word 版在 论文迭代/）
│   ├── reports/           # 实测报告：部署、PD、megakernel、探针、P3 实验
│   └── references/        # 20 篇英文文献综述 + 21 篇 megakernel 论文速读索引
├── src/                   # 调度骨架：config/types/kv_store/megakernel hooks 等
├── kernel/                # HIP kernel 与 bindings
│   ├── moe_kernels.hip        # 6 个基础 MoE kernel（count/plan/scatter/gemm1/gemm2/combine）
│   ├── gemm_opt.hip           # warp-per-output + uint4 优化版 GEMM
│   ├── fp8_gemm.hip           # FP8 读时解压 GEMM（位构造 + 次正规表）
│   ├── moe_megakernel.hip     # persistent 单 kernel 四阶段融合 + grid_barrier
│   ├── v4_attention_gemm.hip  # MLA attention GEMM 化（结合律重排）
│   ├── bindings_fp8.hip       # FP8 分阶段 bindings（端到端路径）
│   └── persistent_probe.hip   # gfx936 persistent kernel 能力探针
├── probe/                 # 部署与端到端脚本（load_v4_fp8_allgpu / pd_node / e2e_mix 等）
├── tests/                 # 正确性与消融测试
├── results/               # 实测 CSV/JSON 数据
└── figures/               # 论文配图（PNG + EPS 可编辑源）
```

## 复现

### 环境

- 硬件：8×BW1000 或兼容 gfx936 的 DCU（DTK 26.10，hipcc）
- 软件：torch 2.11/2.13（HIP 构建）、transformers 5.16–5.20、safetensors
- 模型：DeepSeek-V4-Flash FP8-Channel（本地路径见脚本参数）

### 关键命令

```bash
# 1) 环境探针（persistent kernel 能力验证）
/opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 kernel/persistent_probe.hip -o /tmp/probe
HIP_VISIBLE_DEVICES=0 /tmp/probe

# 2) FP8 全 GPU 部署 + 生成
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 probe/load_v4_fp8_allgpu.py

# 3) PD 分离（两端分别执行）
HIP_VISIBLE_DEVICES=0,...,7 python3 probe/pd_node_p.py --port 9100 --prompt "..."
python3 probe/pd_node_d.py --peer-host <P_IP> --port 9100 --new-tokens 16

# 4) Megakernel 端到端混合推理（transformers + FP8 experts patch）
HIP_VISIBLE_DEVICES=0,...,7 python3 probe/e2e_megakernel_mix.py

# 5) 单 kernel megakernel 正确性/性能（standalone）
HIP_VISIBLE_DEVICES=0 /tmp/test_mega_real    # 编译命令见 docs/reports/MEGAKERNEL实现说明
```

## 关于 megakernel 的使用说明

本项目**实现了完整的 persistent megakernel**（`kernel/moe_megakernel.hip`，单 kernel 融合 dispatch→GEMM1→GEMM2→combine，5 次设备端 grid_barrier 交接，真实形状数值误差 0.18%），但端到端生成路径实际使用的是 `bindings_fp8.hip` 的**分阶段 4-launch 路径**（1.7 ms/层，快于融合版 3.31 ms/层）。结论：在 decode 单层 1.7 ms 的量级下，启动开销不是瓶颈，栅障串行化开销超过启动收益——这一负面结果有文献支撑（见 `docs/references/` 中 Understanding Megakernels / One Megakernel is Not Enough），并写入论文 §4.5。

## 论文

- 最新版本：`docs/papers/v7_DeepSeek_V4-Flash_国产DCU上FP8部署与异构PD分离推理.md`（31 篇参考文献，面向《计算机研究与发展》版式）
- Word 版：`/home/mega kernel/论文迭代/v7_*.docx`
- 核心论点：在缺少 FP8/MFMA 硬件的国产加速器上，权重 FP8 常驻 + 软件读时解压 + 访存并行重构可实现高效推理，性能上限由权重读取带宽（约 208 tok/s）而非算力决定。

## 数据可用性

`results/` 含实测 CSV/JSON；`docs/reports/` 含完整测试报告（含失败尝试与根因分析）。模型权重与外部数据集不在本仓库中。

## License

见 [LICENSE](LICENSE)。学术研究使用请引用本项目的论文。
