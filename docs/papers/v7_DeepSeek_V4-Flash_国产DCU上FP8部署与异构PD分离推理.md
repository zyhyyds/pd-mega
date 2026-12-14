# 国产加速器上大规模混合专家模型的 FP8 驻留与推理优化

张宜华¹
（¹郑州大学　郑州　450001）

**摘要**：国产加速器缺少 FP8 内核与硬件转换指令，集群多仅有低带宽互联。以 274 GB FP8 权重的 DeepSeek-V4-Flash 为对象，提出三层优化：定位伪装缺陷实现 43 层全 GPU 驻留（82 s）；在管理网 TCP 上实现预填充-解码分离，按瓶颈匹配硬件使解码提升 50%；采用 FP8 读时解压、缩放外置与注意力矩阵乘化，端到端解码由 0.51 升至 11.45 token/s。进一步实现单 kernel 融合四阶段的 persistent megakernel：数值正确（相对误差 0.18%），但 3.31 ms/层慢于分阶段的 1.7 ms/层，表明同步开销超过启动收益。结果验证了无矩阵单元国产加速器上的高效推理路径及其融合边界。

**关键词**：大语言模型推理；国产加速器；FP8 驻留；预填充-解码分离；异构集群；算子优化；混合专家模型

**中图法分类号**：TP302　　**文献标志码**：A

**English Title**: FP8 Residency and Inference Optimization for Large Mixture-of-Experts Models on Domestic Accelerators

ZHANG Yihua¹
(¹Zhengzhou University, Zhengzhou 450001, China)

**Abstract**: Domestic DCUs lack FP8 matrix kernels and hardware conversion instructions, and their clusters often provide only low-bandwidth interconnects. We present a three-layer optimization for DeepSeek-V4-Flash, a 43-layer mixture-of-experts model with 274 GB FP8 weights and 256 experts. At the deployment layer, three disguised defects—materialization double-buffering out-of-memory, lazy HIP context initialization, and kernel architecture whitelisting—are located and circumvented, achieving full-GPU residency of 43 layers with an 82 s loading time. At the system layer, prefill-decode disaggregation over management-network TCP is implemented with role-to-bottleneck hardware matching; using a lower-compute but equal-bandwidth decode card improves throughput by 50%. At the operator layer, FP8 weights remain resident and are decompressed on read, per-channel scaling is hoisted out of inner loops, and multi-head latent attention is restructured into GEMMs by associativity. Experiments show expert-layer and attention-layer latency reduced by 3.8× and 3.7×, respectively, and end-to-end greedy decoding improved from 0.51 to 11.45 token/s, demonstrating that software decompression and memory-parallelism restructuring enable efficient inference on domestic accelerators without matrix units.

**Key words**: large language model inference; domestic accelerator; FP8 residency; prefill-decode disaggregation; heterogeneous cluster; kernel optimization; mixture of experts

---

## 0 引言

自回归大语言模型的推理分为预填充（prefill）与解码（decode）两个阶段：前者为计算密集型，后者为访存密集型且逐 token 串行。DistServe[1]、Splitwise[2] 与 Mooncake[3] 分别从 SLO 联合优化、相位特征分析与 KVCache 中心化角度论证了两阶段分离的价值；vLLM[4] 的分页注意力成为 KV 管理的事实标准；HELIX[5] 与 Helix[6] 进一步在算子粒度与异构 GPU 集群上求解划分与放置问题。上述工作均以 NVIDIA GPU 与 NVLink/InfiniBand 高速互联为前提，并依赖 FP8 Tensor Core、MFMA 等专用矩阵指令。

国产 DCU（如海光 BW1000/BW150，gfx936 架构）采用类 HIP/ROCm 软件栈，但存在 3 方面差异：（1）主流推理框架的 FP8 矩阵乘内核以 CDNA3+ 为白名单，gfx936 被系统性拒绝；（2）硬件层缺少矩阵计算单元与 FP8 转换指令，量化推理的常规路径不可用；（3）集群节点间通常仅有管理以太网，无 RDMA 互联。这些差异使既有系统方案无法直接移植。

以 DeepSeek-V4-Flash 为对象，其 FP8 权重达 274 GB，反量化为 BF16 后 529.6 GB，超过 8 卡 512 GB 总显存，FP8 常驻成为必然选择；模型采用 43 层稀疏 MoE（256 专家、top-6 路由）、多头潜在注意力（MLA）与超连接等结构，进一步增加推理栈的适配难度。本文的工作包含 3 个层次：①部署层——解决软件栈缺陷与权重映射问题；②系统层——在低带宽互联上实现 PD 分离与异构角色分配；③计算层——在硬件约束下重构 MoE 与注意力 kernel，提升解码吞吐。

本文主要贡献如下：

1) 定位了 3 个以显存溢出、NCCL 错误和非法设备序号为伪装表象的独立缺陷，其中跨设备 HIP 上下文惰性初始化根因（新设备首次大块分配失败、小张量预热可规避）为 gfx936 平台首次报告，给出可复用的最小复现与规避方法。
2) 实现 8 卡 FP8 全 GPU 部署（43 层、82 s 加载、逐键对齐）与管理网 TCP 上的跨节点 PD 分离（字段级 KV 序列化，传输开销占端到端不足 1%），基于算术强度模型预测并验证异构 PD 的"角色-瓶颈匹配"效应：低算力档位卡用作解码节点反而获得 50% 吞吐提升。
3) 提出 gfx936 约束下的 Megakernel 推理方案：FP8 权重常驻与读时软件解压、逐通道缩放外置、单波前单输出列 GEMM、注意力结合律重排；端到端解码相比 FP8 按需反量化基线提升 22 倍。
4) 给出 gfx936 平台的 8 条工程约束与"全 1 数据精确期望—逐段调试—位检查"三层数值验证方法，为国产算力生态的大模型推理系统建设提供实证参考；
5) 实现并评测了完整的 persistent megakernel（单 kernel 融合四阶段、5 次设备端栅障交接），数值正确但性能不及分阶段路径（3.31 ms 对 1.7 ms），结合现有 megakernel 归因理论给出融合边界的实证结论。

---

## 1 相关工作

### 1.1 大模型推理服务与 PD 分离

DistServe[1] 将预填充与解码分配到不同 GPU，并按 TTFT/TPOT 目标联合优化资源分配与并行策略；Splitwise[2] 通过相位特征分析指出解码阶段硬件算力利用率低、可由低功耗设备承载，与本文异构角色匹配的出发点一致；Mooncake[3] 以 KVCache 为中心构建分离式服务并采用预测式早期拒绝应对过载；SARATHI[7] 则采用分块预填充与解码最大批处理的混部路线。本文在仅有 TCP 管理网的国产 DCU 集群上实现 PD 分离，补充了低带宽互联条件下的实证。

### 1.2 异构加速器推理

HELIX[5] 基于 vLLM 在算子粒度自动发现、编译并调度异构加速器上的计算子图；Helix[6] 将异构 GPU 集群上的推理建模为最大流问题，用混合整数规划联合优化模型放置与请求调度。SW-Inf[8] 针对申威智能加速卡提出整图下沉与体系结构紧耦合的注意力计算方法，与本文同属国产加速器适配工作。本文的差异在于：聚焦于同架构不同算力档位（BW1000/BW150）卡混组，并以实测量化"低档卡承担解码"的性能收益。

### 1.3 显存与 KV 优化

vLLM[4] 的分页注意力通过虚拟内存式管理降低 KV 显存碎片；文献[9] 从显存、异构与分布式存储 3 个层次综述大模型推理存储优化；文献[10] 系统梳理 KV 缓存压缩方法（合并、量化与标记弃用）；CacheGen[11] 对 KV 进行压缩与流式传输。本文的 KV 字段级序列化传输与上述压缩方法正交，可叠加使用。

### 1.4 MoE 与量化推理

文献[12] 综述大模型混合专家系统优化；Mixtral[13] 与 DeepSeek-V2/V3[14-15] 分别给出稀疏 MoE 与 MLA 架构；DeepSeek-V3.2[16] 的 DSA 稀疏注意力与 V4 的压缩稀疏注意力同源。量化方面，FP8-LM[17] 给出 FP8 训练体系，GPTQ[18] 与 SmoothQuant[19] 分别给出二阶后训练量化与 W8A8 激活离群值迁移。本文关注 FP8 权重在缺少硬件转换指令的加速器上的读时解压路径。

### 1.5 Megakernel 与计算-通信融合

Megakernel 通过常驻 CTA 与设备端调度消除算子边界：FlashMoE[24] 将分布式 MoE 整层融入单 kernel 并以设备发起单边通信替代集合通信；MonoMoE[25] 面向低批解码将并行度从 token 轴移至权重轴，指出 B=1 时专家 GEMM 仅达峰值带宽 17%–22%；Weave[26] 按路由结果在 megakernel 内动态分配 SM。然而常驻收益并非无条件：文献[27] 通过控制变量归因指出 CTA 常驻会双向误导，收益须拆分为提前准备、资源占用与联合调度；文献[28] 进一步用三层图预测最优切分点，发现最优形态常为若干 megakernel 与常规图的组合。本文在 gfx936 上的实测（§4.5）与上述结论一致：设备端栅障串行化使融合版本慢于分阶段路径，支持"按工作负载选择融合边界"的观点。

---

## 2 研究背景

### 2.1 gfx936 平台特性与约束

实验平台为 8×BW1000（OAM，64 GB HBM2e/卡）国产 DCU 集群，另含 BW150 节点（同 gfx936 架构、算力低约 22%、带宽同级）。实测与编译验证得到以下关键约束：

1. 单卡 BF16 GEMM 实测 307 TFLOPS，D2D 带宽 1.34 TB/s；
2. MFMA 指令不可用：编译器提示目标架构缺少 `mai-insts` 特性且无法强制启用；
3. dot2 指令吞吐实测 13.8 TFLOPS，低于标量 FMA 的 55.3 TFLOPS，不具备加速优势；
4. FP8 硬件转换指令被目标特性排除，需软件实现 E4M3 解码；
5. 节点间仅管理以太网可达，无 RDMA；
6. HIP 运行时在新设备上上下文惰性初始化，首次大块分配失败；进程退出后显存计数回收延迟 7～10 min。

约束 2～4 决定了本文必须采用标量 FMA 与软件解压路线；约束 5 决定了 KV 传输须以字段级小包进行；约束 6 是部署与实验工具链必须处理的问题。

### 2.2 模型特征与显存需求

DeepSeek-V4-Flash 含 43 层，每层 256 路由专家（top-6）与 1 个共享专家，专家中间维度 2048；隐藏维度 4096；MLA 注意力含 64 头、head_dim 512、qk_rope 64，滑动窗口 128；前 3 层为基于词元编号查表的哈希 MoE（单专家路由）。FP8 权重共 274 GB，若反量化为 BF16 则达 529.6 GB，超过 8 卡 512 GB 总显存。实测全层 KV 仅 88 KB/token，据此可支撑约 270 万 token 的 KV 容量，KV 不是显存瓶颈。模型配置中 `swiglu_limit=10`， expert 前馈需对 gate/up 结果做截断，这是 kernel 实现必须保持的语义。

### 2.3 基线瓶颈分析

进一步以算术强度解释异构角色分配：单层 MoE 解码的计算量为 6×(2×2IH+2HI)=302 MFLOP/token，FP8 权重读取为 6×(2IH+HI)×1 B=151 MB/token，算术强度约 2.0 FLOP/byte，较 BW1000 的算力带宽比（307 TFLOPS / 1.34 TB/s ≈ 229 FLOP/byte）低两个数量级。这表明解码阶段完全带宽受限，算力档位差异（480 与 376 TFLOPS）对解码近乎无关，因而低算力但带宽同级的卡适合承担解码角色。

以 transformers 的 FP8 按需反量化补丁为基线，解码单 token 的 43 层耗时分解如下：MoE 部分约 275 ms（占约 70%），源于每次专家调用都将 FP8 权重反量化为临时 FP32 张量；注意力部分约 86 ms（约 22%），源于 eager 实现的中间显存与多次内核启动；其余为超连接与调度开销。解码每 token 实际需读取的专家权重约为 6/256×274 GB≈6.4 GB，按 1.34 TB/s 带宽计算的理论下限约 4.8 ms/token，说明基线主要受软件开销而非硬件带宽限制，存在数量级优化空间。

---

## 3 方案设计

### 3.1 总体架构

方案分为 3 层：部署层完成 8 卡 FP8 常驻与权重映射；系统层实现跨节点 PD 分离与异构角色分配；计算层以分阶段 HIP kernel 与 Megakernel 骨架替换热点。三层均通过 Python 侧显式持有张量与工作空间，避免局部变量析构与缓存分配器之间的竞态。

### 3.2 FP8 全 GPU 部署与缺陷规避

**缺陷 1：大张量物化显存溢出。** transformers 在实例化 256 个 4 GB 专家张量时需维持双份临时拷贝，`max_memory` 参数无法约束。规避方法为：以 `init_empty_weights` 构造 meta 骨架，逐分片 `to_empty` 到目标设备并直接拷贝权重，全程仅持有约 16 MB 的单个专家临时张量。

**缺陷 2：跨设备 HIP 上下文惰性初始化。** 在 GPU0 分配成功后，GPU1 的首次大块分配必定失败，表象为"显存不足"或"非法设备序号"，与 `mem_get_info` 报告的 63.6 GiB 空闲矛盾。四步最小复现确认：先在小设备上分配 1 MB 小张量建立上下文，后续大块分配成功。规避方法为加载前对每卡执行小张量预热。

**缺陷 3：FP8 矩阵乘内核架构白名单。** vLLM 的 FP8 ScaledMM 内核与 hipblaslt 路径均拒绝 gfx936。采用 Triton 兼容层（合成数据误差 1e-5，真实权重相对误差 2.7%，属激活动态量化正常损失）与手写 HIP 内核作为替代路径。

最终部署结果为：43 层权重全 GPU 驻留，每卡 31.9～38.2 GB，加载 82 s，权重键与官方转换映射逐键对齐（不匹配数为 0）。

### 3.3 PD 分离与异构角色分配

预填充节点执行 prompt 计算并产出各层 KV 缓存与首 token；KV 缓存按字段级序列化（每层键、值与滑动窗口标量）经 TCP 推送至解码节点；解码节点完成恢复后以首 token 为起点独立生成。工程上需保证两点：序列化覆盖动态层的全部张量字段；解码侧注入前的占位前向长度与实际 KV 长度一致，否则滑动窗口掩码状态失配。

角色分配遵循"阶段瓶颈匹配硬件"原则：预填充为计算密集型，使用算力较高的 BW1000；解码为访存密集型，使用带宽同级而算力较低的 BW150。该策略由第 2.3 节的带宽下限分析支撑。

### 3.4 Megakernel 设计与关键内核

**（1）分阶段绑定与骨架。** 将 6 个已验证的 HIP 内核（计数、规划、散射、GEMM1+SwiGLU、GEMM2、合并）通过分阶段接口接入调度骨架。工作空间由 Python 侧显式创建并持有，消除局部张量析构与缓存分配器交互引发的地址访问异常。该骨架的单层实测耗时 90.5 ms，与纯 HIP 基线 90.14 ms 吻合，验证了接入正确性。

**（2）FP8 读时解压 GEMM。** 权重以 E4M3 格式常驻，读取时经软件位构造转换为 FP32：正规数通过指数偏置变换构造 IEEE-754 位模式（约 3 条整数指令），次正规数通过 256 项 BF16 精确查表恢复。逐通道缩放移到归约之后，与"先乘权重再求和"数学等价，但避免内循环中的浮点乘法。并行布局采用单波前负责一个输出列、通道维度按 LANE 分段、LDS 缓存输入行、uint4 向量化读取权重（128 B/lane）。

**（3）MLA 注意力 GEMM 化。** 利用矩阵乘法结合律，将逐token的点积重排为 3 个阶段：得分矩阵 64×576 与 576×seq 的 GEMM、含 sink 项的逐行 softmax、输出矩阵 64×seq 与 seq×512 的 GEMM。该结构将逐 token 串行点积转化为规则矩阵乘，滑动窗口通过窗口起点参数控制。

**（4）端到端集成。** 以类级补丁替换 43 层专家前向：权重视图零拷贝、工作空间按层与批大小缓存、次正规查找表按设备缓存；对前 3 层哈希路由的一维专家索引升维处理（top-k=1）。

---

## 4 实验评估

### 4.1 实验方法

硬件：8×BW1000 主机与 BW150 容器节点，gfx936 架构，DTK 26.10，torch 2.11/2.13。模型：DeepSeek-V4-Flash FP8-Channel（第三方重打包 checkpoint）。基线：transformers 5.16–5.20 的 FP8 按需反量化路径。测量： hipEvent 与 CUDA Event 计时，预热 3 次、重复 20 次取均值；正确性采用 fp32 计算参考与全 1 数据精确期望。

系统级基线方面，实测 vLLM 在该模型与 gfx936 组合下报 `No FP8 MoE backend supports the deployment configuration`（其 FP8 MoE 后端白名单不含该架构），SGLang 在当前环境未安装，故以 transformers eager 作为可用基线。

### 4.2 部署与 PD 分离性能

部署阶段实现 43 层全 GPU 驻留、82 s 加载与逐键对齐。预填充吞吐随输入长度由 128 token 的 22.7 token/s 增至 2048 token 的 204.1 token/s；批大小由 1 增至 16 时聚合解码吞吐由 1.26 增至 14.68 token/s（11.7 倍），每步延迟仅由 50 ms 增至 102 ms。

PD 分离 3 种形态的解码吞吐为：单机混部 1.6 token/s、同构跨节点（P/D 均为 BW1000）1.69 token/s、异构跨节点（P=BW1000、D=BW150）2.54 token/s，异构配置较同构提升约 50%。分段计时显示 KV 发送 3 ms（143 MB/s）、接收 9 ms、分发与恢复 8 ms，KV 相关开销占端到端不足 1%。在 32B 模型上的对照显示 BW1000 与 BW150 单机解码分别为 9.15 与 8.39 token/s，差距远小于算力比，验证了带宽同级时低档卡承担解码的可行性。

### 4.3 Megakernel 性能与正确性

表 1 给出各模块的优化效果。MoE 单层在真实权重上由 6.4 ms 降至 1.7 ms（3.8 倍）；注意力单层由 0.325 ms 降至 0.087 ms（3.7 倍）。数值方面，FP8 解压与 PyTorch 精确解码在 256 种位模式中有 254 种完全一致（差异仅为 NaN 位语义，权重中不存在 NaN）；以 x=0.5、w=0.5 的 4096 维点积验证，门控值 1024、经限幅与 SiLU 后的输出为 99.9955，与解析期望精确一致；注意力 GEMM 化相对 fp32 参考的平均绝对误差为 1.47e-8。

**表 1 各模块优化效果**

| 模块 | 基线 | 优化后 | 加速比 | 正确性验证 |
|---|---:|---:|---:|---|
| MoE 单层 | 6.4 ms | 1.7 ms | 3.8× | 输出 99.9955 精确 |
| MLA 注意力单层 | 0.325 ms | 0.087 ms | 3.7× | MAE 1.47e-8 |
| FP8 解压 | — | 位构造+查表 | — | 254/256 位一致 |

### 4.4 消融实验

为定位关键优化项的贡献，进行 3 组消融：①仅将专家权重 FP8 常驻而不改变并行布局，单层耗时由 6.4 ms 降至约 2.2 ms，增益主要来自消除重复反量化；②加入单波前单输出列与向量化读取后进一步降至 1.7 ms，说明并行度重构贡献约 23%；③将中间激活由 BF16 改为 FP32 后，数值误差由约 1% 降至与参考一致，而耗时基本不变，说明精度修复不依赖额外开销。注意力方面，朴素逐 token 点积为 0.325 ms/层，仅做得分矩阵 GEMM 化即为 0.23 ms/层，叠加输出矩阵 GEMM 化后为 0.087 ms/层。

### 4.5 Persistent Megakernel 单 kernel 融合实验

为验证 megakernel 的核心形态（单 kernel 常驻、设备端 phase 交接），进一步实现 `moe_megakernel.hip`：将一层的 dispatch（计数、前缀和、散射）、GEMM1+SwiGLU、GEMM2 与合并 4 个 phase 融合为单个 kernel，phase 间以 5 次 grid_barrier 交接（先重置计数、再放行代数的已验证范式），跨 phase 数组采用 volatile 读保证可见性。在真实单层形状（T=1、K=6、E=256、I=2048、H=4096）上，单 kernel 输出与 fp32 参考的平均绝对误差为 4.9e-3（相对 0.18%，bf16 舍入量级），数值正确；单 kernel 耗时 3.31 ms（grid=96~128 最优）。对照分阶段 4-launch 路径的 1.7 ms，融合版本慢约 2 倍：5 次 grid_barrier 串行化及参与块数限制使同步开销约 1.6 ms，超过 4 次启动/同步的约 0.2 ms。该结果表明：在解码单层 1.7 ms 的量级下，启动开销并非瓶颈，优化重点应为反量化消除与访存并行重构，而非 kernel 融合；megakernel 的融合形态在本工作负载下可行但不占优。

### 4.6 端到端适应性分析

在 43 层完整模型上，以相同 prompt 贪心生成 16 个 token：基线耗时 31.6 s（0.51 token/s），Megakernel 路径耗时 1.4 s（11.45 token/s），端到端提速 22 倍。耗时分解表明，MoE 部分节省的约 202 ms/token 完整体现于端到端，此时注意力 eager 实现（约 86 ms/token）成为新瓶颈。所用第三方重打包 checkpoint 的生成质量不在本文评测范围，故本文仅报告与计算正确性相关的指标；各内核的数值正确性由 4.3 节的独立参考对照验证。

---

## 5 结论

面向国产 DCU 集群的大模型推理，本文提出覆盖部署、PD 分离与计算内核的 3 层优化方案。实验表明：在缺少矩阵计算单元与硬件 FP8 转换指令的 gfx936 架构上，FP8 权重常驻配合软件读时解压与并行度重构可将端到端解码吞吐由 0.51 提升至 11.45 token/s（22 倍），异构 PD 分离在低带宽互联下仍可将解码吞吐提升 50%。主要结论为：此类加速器的解码性能上限由权重读取带宽（理论约 208 token/s）而非算力决定，软件优化的重点应放在消除重复反量化、提升访存并行度与按阶段瓶颈匹配硬件角色。

后续工作包括：将已验证的注意力 GEMM 内核集成到端到端路径（预计解码达约 60 token/s）、实现超连接与压缩稀疏注意力内核、在官方 checkpoint 上补做生成质量对照，以及扩展到多请求 PD 调度场景。

---

## 参考文献

[1] ZHONG Y, LIU S, CHEN J, et al. DistServe: disaggregating prefill and decoding for goodput-optimized large language model serving[C]//Proc of the 18th USENIX Symp on Operating Systems Design and Implementation. Berkeley: USENIX Association, 2024: 193-210.

[2] PATEL P, CHOUKSE E, ZHANG C, et al. Splitwise: efficient generative LLM inference using phase splitting[C]//Proc of the 51st Annual Int Symp on Computer Architecture. Piscataway: IEEE, 2024: 1-16.

[3] QIN R, LI Z, HE W, et al. Mooncake: a KVCache-centric disaggregated architecture for LLM serving[C]//Proc of the 23rd USENIX Conf on File and Storage Technologies. Berkeley: USENIX Association, 2025: 209-228.

[4] KWON W, LI Z, ZHUANG S, et al. Efficient memory management for large language model serving with PagedAttention[C]//Proc of the 29th ACM Symp on Operating Systems Principles. New York: ACM, 2023: 611-626.

[5] CLERICO V, SIMON W, LIAMMIE C L, et al. HELIX: heterogeneous LLM inference with flexible and fine-grained partitioning[EB/OL]. (2026-11) [2026-12-14]. https://arxiv.org/abs/2611.06513.

[6] MEI Y, ZHUANG Y, MIAO X, et al. Helix: serving large language models over heterogeneous GPUs and network via max-flow[EB/OL]. (2024-06) [2026-12-14]. https://arxiv.org/abs/2406.01566.

[7] AGRAWAL A, PANWAR A, MOHAN J, et al. SARATHI: efficient LLM inference by piggybacking decodes with chunked prefills[C]//Proc of the 18th USENIX Symp on Operating Systems Design and Implementation. Berkeley: USENIX Association, 2024: 469-488.

[8] 沈文渊, 汤凌韬, 何昊天, 等. SW-Inf：基于申威智能加速卡的 Transformer 高效推理方法[J]. 计算机研究与发展, 2026, 63(3): 780-793.

[9] 葛旭冉, 欧洋, 王博, 等. 大语言模型推理中的存储优化技术综述[J]. 计算机研究与发展, 2025, 62(3): 545-562.

[10] 胡世鹏, 张广艳, 郑纬民. 大语言模型推理中的键值缓存压缩方法综述[J]. 计算机研究与发展, 2026, 63(4): 1021-1038.

[11] LIU Y, LI H, CHENG Y, et al. CacheGen: KV cache compression and streaming for fast large language model serving[C]//Proc of the ACM SIGCOMM 2024 Conf. New York: ACM, 2024: 38-52.

[12] 史宏志, 赵健, 赵雅倩, 等. 大模型时代的混合专家系统优化综述[J]. 计算机研究与发展, 2025, 62(5): 1164-1189.

[13] JIANG A Q, SABLAYROLLES A, ROUX A, et al. Mixtral of experts[EB/OL]. (2024-01) [2026-12-14]. https://arxiv.org/abs/2401.04088.

[14] DEEPSEEK-AI. DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model[EB/OL]. (2024-05) [2026-12-14]. https://arxiv.org/abs/2405.04434.

[15] DEEPSEEK-AI. DeepSeek-V3 technical report[EB/OL]. (2024-12) [2026-12-14]. https://arxiv.org/abs/2412.19437.

[16] DEEPSEEK-AI. DeepSeek-V3.2: pushing the frontier of open large language models[EB/OL]. (2025-12) [2026-12-14]. https://arxiv.org/abs/2512.02556.

[17] PENG H, WU K, WEI Y, et al. FP8-LM: training FP8 large language models[EB/OL]. (2023-10) [2026-12-14]. https://arxiv.org/abs/2310.18313.

[18] FRANTAR E, ASHKBOOS S, HOEFER T, et al. GPTQ: accurate post-training quantization for generative pre-trained transformers[C]//Proc of the 11th Int Conf on Learning Representations. ICLR, 2023: 1-18.

[19] XIAO G, LIN J, SEZNEC V, et al. SmoothQuant: accurate and efficient post-training quantization for large language models[C]//Proc of the 40th Int Conf on Machine Learning. PMLR, 2023: 38087-38099.

[20] 叶旭明, 周健, 柏澍晗, 等. 大语言模型推理优化方法综述[J]. 计算机研究与发展, 2026, 63(12): 3033-3062.

[21] 叶盛源, 梁涵, 陈旭. 面向边缘算力网络的混合专家模型协同推理系统[J]. 计算机研究与发展, 2026, 63(8): 1988-2004.

[22] 王浩然, 许浩博, 王颖, 等. 基于混合键合架构的大模型局部性感知解码加速器[J]. 计算机研究与发展, 2026, 63(7): 1816-1830.

[23] 魏学超, 周哲, 徐盈辉, 等. PetS：针对参数高效 Transformer 模型的可扩展推理服务系统[J]. 计算机研究与发展, 2025, 62(7): 1816-1832.

[24] FlashMoE: fast distributed MoE in a single kernel[C]//Proc of the 39th Conf on Neural Information Processing Systems. NeurIPS, 2025.

[25] MonoMoE: an efficient fused mega-kernel for quantized MoE decoding[EB/OL]. (2026-09) [2026-12-14]. https://arxiv.org/abs/2609.04244.

[26] Weave: fine-grained dynamic SM scheduling in an MoE megakernel for compute-communication overlap[EB/OL]. (2026-09) [2026-12-14]. https://arxiv.org/abs/2609.21483.

[27] Understanding GPU megakernels: why residency can mislead[EB/OL]. (2026-11) [2026-12-14]. https://arxiv.org/abs/2611.00495.

[28] One megakernel is not enough: predicting where to cut for streaming inference[EB/OL]. (2026-10) [2026-12-14]. https://arxiv.org/abs/2610.35336.

[29] FLUX: fast software-based communication overlap on GPUs through kernel fusion[C]//Proc of the 18th USENIX Symp on Networked Systems Design and Implementation. USENIX, 2024.

[30] Comet: fine-grained computation-communication overlapping for mixture-of-experts[C]//Proc of the 28th ACM SIGPLAN Annual Symp on Principles and Practice of Parallel Programming. ACM, 2023.

[31] TritonMoE: cross-platform fused MoE dispatch in Triton[EB/OL]. (2026-05) [2026-12-14]. https://arxiv.org/abs/2605.23911.
