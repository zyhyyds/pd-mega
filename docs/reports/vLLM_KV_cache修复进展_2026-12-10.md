# vLLM DCU KV cache 修复进展报告（2026-12-10）

> 承接 `vLLM_DCU_KVCache失效根因定位报告.md`（2026-12-08）。
> 本次新发现：**根因定位报告中的 R1/R3 推测均不正确**，真正根因是 vLLM 原生 C++ writer 在 DCU 上静默失败。

---

## 1. 重大修正：之前的根因判断是错的

### 1.1 R1 推测（已证伪）

`vLLM_DCU_KVCache失效根因定位报告.md` 推测根因是 `vllm_hcu/model_executor/layers/attention_runtime.py`
的 `reshape_and_cache_flash` 要 4D 但 `split_kv_cache` 给 3D。

**证伪证据**：逐层探针 patch `FusedQkvSplitRmsNormRopeAttention.forward` **零调用**；
实际执行路径是标准 `Qwen2Attention` → `vllm.model_executor.layers.attention.Attention`
→ `RocmAttentionImpl`，完全不经过 vllm_hcu 的 fused impl。

> 我曾在 `attention_runtime.py` 实施过 4D view 修复，已**撤销**（从备份恢复），
> 因为它对实际路径无任何影响。

### 1.2 真正根因（已确认）

通过综合探针（`/tmp/probe_chain.py`，归档至 `方案/v3/probe/probe_chain.py`）追踪到实际写入路径：

```
ROCM_ATTN do_kv_cache_update:
  key_cache = PagedAttention.split_kv_cache(kv_cache.transpose(0,1), ...)
    -> key_cache shape=(32425, 4, 16, 16, 8)  [5D head-major]
    -> value_cache shape=(32425, 4, 128, 16)  [4D]
  has_native_layout = True   (stride(0)==shape[1:].numel())
  -> 走 PagedAttention.write_to_paged_cache (C++ writer)
  -> 写入后 kv_cache 非零数 = 0        ← 静默失败，不报错、不写数据
```

C++ writer (`vllm._C_stable_libtorch.reshape_and_cache`) 在 gfx936/DTK2610 上
**静默 no-op**。这与 2026-12-08 定位报告中 FULL cudagraph 捕获时该 kernel 段错误
是**同一 kernel 的两种失败模式**（正常模式静默失败，cudagraph 模式段错误）。

单元测试证据（`/tmp/test_fix_view.py`）：

| writer | 写入结果 |
|---|---|
| `vllm._C.reshape_and_cache` C++ | 静默失败，cache 全零 |
| `triton_reshape_and_cache_flash` Triton（正确 4D/5D view） | **5120/5120 写入成功，数据精确匹配** |
| `vllm_hcu.hcu_ops.reshape_and_cache_flash` HCI op（正确 4D view + tensor scale） | **2560/2560 写入成功，数据精确匹配** |

---

## 2. 已实施的修复

### 2.1 修改的文件（均已备份）

| 文件 | 修改 |
|---|---|
| `/usr/local/lib/python3.12/site-packages/vllm/v1/attention/backends/rocm_attn.py` | `do_kv_cache_update` 中，HCU 平台跳过 C++ writer，强制走 Triton writer |
| `/usr/local/lib/python3.12/site-packages/vllm/v1/attention/ops/chunked_prefill_paged_decode.py` | `has_native_kv_cache_layout` 在 HCU 平台返回 False，使 decode kernel 也走匹配的 Triton 路径 |

备份位置：`方案/v3/backup_vllm_hcu_2026-12-08/`（4 个原文件）。

### 2.2 验证结果

**写入侧已修复**（探针强制 Triton writer 时）：

```
Triton writer: kc=(19695, 4, 16, 16, 8) ndim=5 stride=(8192,2048,128,8,1)
  kc nonzero 0 -> 262144 (+262144)
  kc_nan=0 vc_nan=0 kc_absmax=178.0     ← 写入正确，无 NaN
after write: kv_cache nonzero=524288    ← C++ 修复前是 0
```

**但 generate 完成后**：

```
final kv_cache[0]: nonzero=792576 absmax=nan    ← 出现 NaN
生成输出: '! appearance appearance appearance ...'  ← 仍退化
```

---

## 3. 未解决：写入正确但仍退化

| 现象 | 状态 |
|---|---|
| C++ writer 静默失败 | 已修复（强制 Triton writer） |
| Triton writer 写入数据正确（写入瞬间无 NaN） | 已验证 |
| attention 计算后 KV cache 出现 NaN | **未解决** |
| 首 token logprob 全为 -log(152064)（logits 常数） | **未解决** |
| 生成文本退化为固定 token 重复 | **未解决** |

推测的剩余问题（按可能性）：
1. **prefill 阶段**：`context_attention_fwd` 直接读原始 key/value（不经 cache），
   首 token logits 恒定说明 prefill 输出本身错——可能是 prefill 使用的 RoPE 或
   attention kernel 在 DCU 上也有数值问题。
2. **decode kernel 与 writer 布局仍不完全匹配**：writer 写 5D head-major，
   `chunked_prefill_paged_decode` 读时也用 5D，但 stride 假设可能有细微差异。
3. **NaN 来自 attention softmax**：DCU 上 Triton paged attention kernel 的
   softmax 数值不稳定。

---

## 4. E1 复测结果（已完成，结论修正）

用 `方案/v3/probe/test_moe_kv_cache.py` 在 transformers 5.20.0 下复测 3 个模型：

| 模型 | 层数 | cache 非零 | logits WITH vs NO max diff | decode WITH vs NO |
|---|---:|---|---:|---:|
| GLM-4.7-Flash (MoE) | 47 | 是 (absmax 0.08~0.46) | 1.5（argmax 一致） | **−1.0%** |
| Qwen3-30B-A3B (MoE) | 48 | 是 (absmax 22~139) | 0.78（argmax 一致） | **−8.0%** |
| DeepSeek-R1-7B (dense, 对照) | 28 | 是 (absmax 29~179) | 0.125（argmax 一致） | **−1.2%** |

**结论修正**：旧 E1「MoE 模型 KV cache 无加速」**不是 MoE 特有**——
dense 7B 同样无加速（−1.2%）。这是 **transformers 5.20.0 + DTK 2610 的普遍现象**：
KV cache 数值正确、增量增长正确，但 **WITH cache 反而比 NO cache 慢 1~8%**。
根因可能是 DynamicCache 的 Python 层开销 + DCU 上小 batch GEMM 效率，
需单独定位，不影响 E1 的核心结论（PD 分离 D 端首 token 无法加速仍成立）。

---

## 5. 当前容器状态

- vLLM 源码修改**保留生效**（2 个文件）
- 备份完整保留在 `方案/v3/backup_vllm_hcu_2026-12-08/`
- 所有测试进程已清理
- `hy-smi` 显示 8 卡显存计数虚高（~64 GB/卡），但 torch 实际可分配 68 GB——
  这是 DCU 驱动计数 bug，vLLM 的 `MemorySnapshot` 会误判导致启动失败，
  探针中通过 patch `MemorySnapshot.measure` 绕过（见 `probe_chain.py`）

---

## 6. 下一步（按优先级）

1. **定位 prefill 首 token logits 恒定**：用 transformers 对比 vLLM 的 prefill logits，
   确认是 RoPE / attention / lm_head 哪一层出错。这是最后一道关卡。
2. **检查 decode NaN 来源**：在 `chunked_prefill_paged_decode` 里检查 softmax 输出。
3. **若 1~2 短期无解**：vLLM 在生产级基线仍不可用，项目侧继续用 transformers 路径。
4. **E1 单独立项**：MoE / dense 都无 KV cache 加速，需从 DynamicCache 实现开销切入。

---

## 7. 新增探针脚本

| 路径 | 说明 |
|---|---|
| `方案/v3/probe/probe_chain.py` | 综合探针：追踪实际 KV 写入路径、writer 调用、NaN 来源 |
| `方案/v3/probe/test_moe_kv_cache.py` | MoE/dense KV cache 数值与延迟复测（E1） |
| `方案/v3/probe/test_fix_view.py` | 4D view 修复方案单元测试 |
