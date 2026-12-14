# vLLM 在本容器（DCU）上的 KV Cache 失效 — 根因定位报告

> 日期：2026-12-08
> 场景：新容器接管后，发现 **vLLM 已安装**（与旧容器记录「未安装」矛盾），遂验证其可用性并定位缺陷。
> 结论：**vLLM 可启动但完全不可用于推理**；根因是 **vLLM-HCU 的 KV cache 写入路径失效**，非平台级缺陷。

---

## 0. 一句话结论

vLLM-HCU 0.28.1rc1.dev491 在本容器的 KV cache **写入路径从未生效**（8 层 cache 全零），
导致 attention 输出恒为 0、logits 退化为全常数、生成内容为固定 token 重复。
**transformers 路径的 KV cache 完全正常**，故此为 vLLM-HCU 专属缺陷，可通过修补其 KV store 路径修复。

---

## 1. 与旧容器记录的差异（重要）

| 项 | 旧容器记录（2026-12-08 合集） | 本容器实测（2026-12-08） |
|---|---|---|
| vLLM | NOT INSTALLED（硬阻塞 B2） | **已安装 0.28.1+dtk2610.torch2110.2610151506.g77acaf** |
| vllm_hcu 插件 | 无 | 0.28.1rc1.dev491+dtk2610.torch2110.2610162047.g49beac |
| aiter | NOT INSTALLED | 0.1.7+dtk2610 |
| deep_ep | 1.1.1 | 1.1.0 |
| torch | 2.13.0+dtk2610 | **2.11.0+das.opt1.dtk2610** |
| transformers | 5.16.1 | **5.20.0** |
| triton | 3.7.0 | 3.6.0+dtk2610 |
| sglang | NOT INSTALLED | 仍 NOT INSTALLED |
| /workspace/Megatron-LM | 存在 | **不存在** |
| torch.compile 缓存 | — | 已有（`/root/.cache/vllm/torch_compile_cache/`） |

> 注：`vllm-hcu-doctor` 全部 6 项 PASS，含 `vllm_compatible`（installed vLLM build matches
> supported release line 0.28.1）与 `platform_runtime_patches_armed count=65`。
> **版本不匹配不是根因。**

---

## 2. 复现步骤

### 2.1 vLLM 能启动

```bash
HIP_VISIBLE_DEVICES=0 VLLM_PLUGINS=vllm_hcu \
vllm serve /root/llm-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --served-model-name r1-7b --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.45 --port 8100 --host 127.0.0.1 --enforce-eager
```

- 加载 + 启动耗时约 **70~100 s**，`Application startup complete`。
- **必须加 `--enforce-eager`**：默认配置下 FULL cudagraph 捕获会段错误。

```
Capturing CUDA graphs (PIECEWISE): 100%|██████████| 51/51 [00:07<00:00]
Capturing CUDA graphs (FULL):    0%|          | 0/2   [00:00<?, ?it/s]
[bw68:4576 :0:4576] Caught signal 11 (Segmentation fault: Sent by the kernel at address (nil))
 0  /opt/ucx/lib/libucs.so.0(ucs_handle_error+0x2e4)
 3  /opt/dtk/hip/lib/libgalaxyhip.so.5(+0x52e07f)
 6  /opt/dtk/hip/lib/libgalaxyhip.so.5(hipLaunchKernel+0x7e5)
 7  .../vllm/_C_stable_libtorch.abi3.so(_Z17reshape_and_cacheRN5torch6stable6TensorES2_S2_S2_S2_...)
```

崩溃点 `reshape_and_cache` 与后文 KV cache 写入失效是**同一路径的两面**。

### 2.2 生成结果异常

```bash
curl -s http://127.0.0.1:8100/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"r1-7b","prompt":"The capital of France is","max_tokens":30,"temperature":0}'
```

| 配置 | 输出 | logprobs |
|---|---|---|
| 默认（prefix caching 开） | `locklocklocklock...` / `Parenthood Parent...` | **NaN 报错** |
| 关闭 prefix caching + chunked prefill | `!!!!!!!!!!!!!!!!!!!!!!!!` | 全为 `-11.932055473327637` |

`-11.932055 = -log(152064)`，其中 152064 = R1-7B vocab size
→ **所有 token 的 logprob 完全相同** → logits 是常数向量。

### 2.3 逐层数值探针（定位到 attention）

探针脚本：`方案/v3/probe/probe_vllm_nan.py`（同进程运行，`VLLM_ENABLE_V1_MULTIPROCESSING=0`）。

| 层 | 判定 |
|---|---|
| embed_tokens | 正常 |
| Linear 层（qkv_proj / o_proj 等） | 正常 |
| RMSNorm | 正常 |
| **Qwen2Attention** | **输出全 0**（`shape=(8192, 3584)`） |
| DecoderLayer / Qwen2Model | 全 0（被上游传染） |

### 2.4 KV cache 实测（决定性证据）

```
kv_cache[0] shape=(3409, 2, 16, 512) dtype=torch.bfloat16 全零=True 含NaN=False absmax=0
kv_cache[1..7] 同上
```

**8 层 KV cache 全部为 0**。这就是因：attention 读到 K=0、V=0 → 输出恒 0。

---

## 3. 根因

### 3.1 直接原因

`vllm_hcu` 的 KV store 路径与 vLLM v1 engine 的 cache 接口不匹配，**KV cache 从未被写入**。

运行时调用链：

```
vllm_hcu/model_executor/layers/attention_runtime.py:118
  torch.ops.vllm.fused_qkv_split_rmsnorm_rope_kv_store(...)      # vLLM 注册的自定义 op
    -> attention_runtime.py:180  split_qkv_rms_rotary_embedding_fuse_with_kv_store_quant(...)
       -> :194  kv_cache_loc=None,  k_buffer=key_cache, v_buffer=value_cache
       -> :199  split_kv_cache(kv_cache, kv_axis=kv_axis)
                 # kv_cache_utils.py:31  kv_cache.unbind(kv_axis)  -> 3D (blocks, heads, dim)
       -> :205  if layer_slot_mapping is not None:                  # <== None 时整段跳过
       -> :227  reshape_and_cache_flash(k, v, target_key_cache, ...)
```

而 `reshape_and_cache_flash`（`vllm_hcu/v1/attention/backends/fa_utils.py:262`）要求 **4D** 视图：

```
RuntimeError: cache must be a logical [blocks, pages, heads, dim] view
```

该异常已被单元测试复现（`方案/v3/probe/test_kv_write.py`）：

| 实现 | 结果 |
|---|---|
| `vllm_hcu.reshape_and_cache_flash`（3D 传入） | **抛 RuntimeError**，cache 保持全 0 |
| `vllm.v1.attention.ops.triton_reshape_and_cache_flash`（vLLM 原生） | 正常写入 |

**运行时未崩溃**是因为 `layer_slot_mapping is None` 使整个写入分支被跳过 ——
KV cache 因此永远保持初始的 0。

### 3.2 已排除的因素

| 假设 | 验证方式 | 结果 |
|---|---|---|
| 权重加载错误 | `--load-format dummy`（随机权重） | **同样全常数** → 排除 |
| attention backend 缺陷 | `--attention-backend TRITON_ATTN`（确认生效） | 同样全常数 → 排除 |
| DCU 定制 op 缺陷 | `VLLM_HCU_USE_CUSTOM_OPS=0` | 同样 → 排除 |
| 权重重排路径 | `VLLM_USE_NN=0` | 同样 → 排除 |
| IR custom op | `--ir-op-priority '{"rms_norm":["native"]}'` | 同样 → 排除 |
| IR custom op 全集 | `--compilation-config '{"custom_ops":[]}'` | 同样 → 排除 |
| fused KV store 融合 | `VLLM_HCU_USE_FUSED_QKV_SPLIT_RMS_ROPE_KVSTORE=0` | 同样 → 排除 |
| hcu flash attention | `VLLM_HCU_USE_FLASH_ATTN=0` | 同样 → 排除 |
| KV cache 布局 | `VLLM_KV_CACHE_LAYOUT=LBHNC` | 同样 → 排除（LBNHC 根本不支持） |

### 3.3 与平台缺陷的区分（重要）

transformers 路径在同一权重、同一 GPU 上 **KV cache 完全正常**：

```
past_key_values: DynamicCache, 28 层
  layer0: keys.shape=(1, 4, 5, 128) absmax=179   全零=False
  layer1: keys.shape=(1, 4, 5, 128) absmax=73    全零=False
增量 decode 后 layer0: keys.shape=(1, 4, 6, 128)   # 5 -> 6，缓存确实在增长
增量 logits[0,:5] (有cache): [13.0, 14.625, 9.75, 14.1875, 10.75]   # 数值正常
```

→ **DCU 平台的 KV cache 机制本身没问题**；问题在 vLLM-HCU 的实现。
这与旧合集 E1「transformers 下 MoE 模型 KV cache 几乎无加速」是**两个独立问题**，不可混为一谈。

---

## 4. 影响与可用性判定

| 用途 | 判定 |
|---|---|
| vLLM 生产级 serving 基线（B0/B1） | **不可用**（输出恒为固定 token） |
| SGLang PD disaggregation | 不可用（sglang 未安装） |
| aiter FP8 调参 | aiter 已装，但依赖 vLLM serving，同样受阻 |
| 硬阻塞 B2 状态 | 「未安装」→ **「已安装但不可用」**，实质仍阻塞 |
| transformers 端到端 baseline | **可用**（KV cache / 数值均正常） |
| v3 自研 kernel / cost model / PD 机制 | **可用**（已复现，见 §5） |

**结论：vLLM 的引入没有解除 B2，只是把阻塞原因从「装不上」换成「装上了但算不对」。**

---

## 5. 同步复现结果（v3 既有资产全部正常）

| 项目 | 旧容器记录 | 本容器实测 | 判定 |
|---|---|---|---|
| MoE kernel 主用例 `256/4096/1280/256/4` | 90.072 ms / 2842 tok/s / fail_ratio 0 | **90.1361 ms / 2840 tok/s / fail_ratio 0.0000 (0/32)** | 一致 |
| MoE kernel 小用例 `4/64/32/4/2` | 0.028 ms | **0.0282 ms / fail_ratio 0** | 一致 |
| v3 骨架自检 `--dry-run` | 通过 | 通过（`correctness_pass=true`, `server_launches=0`） | 一致 |
| 成本模型保守档 | B2 单token +6.9%（劣化） | **+6.9%** | 一致 |
| 成本模型默认档 | — | B2 相对 B1 单token −6.3% | 默认档为乐观档 |
| 7B 权重完整性 | 15 GB | 2 分片 15.23 GB，与 index metadata 一致 | 正常 |

编译命令（路径含空格，须先复制到无空格路径）：

```bash
cp "/home/mega kernel/方案/v3/kernel/moe_kernels.hip" /tmp/
cp "/home/mega kernel/方案/v3/kernel/baseline_raw.hip" /tmp/
cd /tmp && /opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O2 -I/tmp baseline_raw.hip -o baseline
HIP_VISIBLE_DEVICES=0 /tmp/baseline 256 4096 1280 256 4 0
```

---

## 6. 修复路线（建议）

按投入产出排序：

### R1（推荐）修补 `reshape_and_cache_flash` 的视图契约

问题点：`split_kv_cache` 的 `unbind(kv_axis)` 产出 3D `(blocks, heads, dim)`，
而 `reshape_and_cache_flash` 要求 4D `[blocks, pages, heads, dim]`。

- 在 `attention_runtime.py:199` 处改为按 hcu 契约构造 4D view（把 KV 轴还原成 page 维），或
- 让 `reshape_and_cache_flash` 接受 3D 并自行 reshape。

修复后需验证：KV cache absmax ≠ 0 且 logits 非常数。

### R2 补齐 `layer_slot_mapping`

`attention_runtime.py:205` 的 `if layer_slot_mapping is not None:` 在当前 vLLM v1
接口下恒为假，导致整个写入分支被跳过。需从 `kv_cache_loc` 或 forward context
取得 slot mapping，或删除该分支改走统一写入路径。

### R3 回退到 vLLM 原生写入路径

`vllm_hcu` 已有 fallback 分支（`fa_utils.py:304`，`custom_ops_enabled()` 为假时走
`triton_reshape_and_cache_flash`）。可尝试强制该分支，并确认其与 hcu attention
backend 的 layout 假设一致。

### R4 上报海光 / 换版本

`vllm_hcu` 为 `0.28.1rc1.dev491+g49beac`，`vllm` 为 `0.28.1+g77acaf`，两者构建时间
相差 1 天。若有配套的 vllm_hcu + vllm 组合 release，应整体升级。
（注：`vllm-hcu-doctor` 的 `vllm_compatible` 检查当前为 PASS，可能未覆盖此问题。）

### R5 项目侧的绕行

在修复前，生产级基线仍可用 **transformers 路径**建立（KV cache 与数值均正常），
并把 vLLM 侧的产出留待修复后再测。注意：**不得**用 transformers 路径的 TTFT/ITL
去填 `cost_model.py` 里标注为「生产级 serving 基线」的参数。

---

## 7. 产出文件

| 路径 | 说明 |
|---|---|
| `方案/v3/probe/probe_vllm_nan.py` | 逐层数值探针（定位 attention 输出全 0 + KV cache 全 0） |
| `方案/v3/probe/test_kv_write.py` | `reshape_and_cache_flash` 单元测试（复现 RuntimeError） |
| `方案/v3/probe/test_transformers_kv.py` | transformers 路径 KV cache 对照（证明平台无缺陷） |
| `方案/v3/probe/probe_vllm_serve.sh` | vLLM 启动/等待/推理/清理一体的探针脚本 |

---

## 8. 纪律提醒

- 本报告全部数值为**本容器实测**，与旧容器记录已逐项对齐。
- 「transformers 正常」不代表「DCU 平台 KV cache 已验证」，旧合集 E1 的 MoE KV cache
  无加速问题仍未解释（见 `04_待办与未解决问题.md` E1）。
- vLLM 在修复前**不得**用于任何性能结论或成本模型参数替换。
