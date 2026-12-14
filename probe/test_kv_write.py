"""hcu_ops.reshape_and_cache_flash 单元测试：验证 DCU 上 KV cache 写入是否生效。"""
import torch

from vllm_hcu.v1.attention.backends.fa_utils import reshape_and_cache_flash

dev = "cuda:0"
num_blocks, num_kv_heads, head_size = 8, 4, 64
num_slots = 5

key_cache = torch.zeros(num_blocks, num_kv_heads, head_size,
                        dtype=torch.bfloat16, device=dev)
value_cache = torch.zeros_like(key_cache)
k = torch.randn(num_slots, num_kv_heads, head_size,
                dtype=torch.bfloat16, device=dev)
v = torch.randn(num_slots, num_kv_heads, head_size,
                dtype=torch.bfloat16, device=dev)
slot_mapping = torch.arange(num_slots, dtype=torch.int64, device=dev)

print("调用前 key_cache 非零元素:", (key_cache != 0).sum().item())
try:
    reshape_and_cache_flash(k, v, key_cache, value_cache, slot_mapping,
                            "auto", None, None)
    torch.cuda.synchronize()
    print("reshape_and_cache_flash 调用成功")
except Exception as e:
    print("调用异常:", type(e).__name__, e)

nz = (key_cache != 0).sum().item()
nzv = (value_cache != 0).sum().item()
print(f"调用后 key_cache 非零元素: {nz}  (期望 {num_slots*num_kv_heads*head_size})")
print(f"调用后 value_cache 非零元素: {nzv}")
if nz:
    print("slot0 是否等于 k[0]:", torch.equal(key_cache[0], k[0]))
    print("slot0 前 8 值:", key_cache[0].flatten()[:8].tolist())
    print("k[0]   前 8 值:", k[0].flatten()[:8].tolist())

# 对照：vLLM 原生 triton 实现
print("\n--- 对照：vLLM 原生 triton_reshape_and_cache_flash ---")
try:
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )
    key_cache2 = torch.zeros(num_blocks, num_kv_heads, head_size,
                             dtype=torch.bfloat16, device=dev)
    value_cache2 = torch.zeros_like(key_cache2)
    triton_reshape_and_cache_flash(k, v, key_cache2, value_cache2,
                                   slot_mapping, "auto", None, None)
    torch.cuda.synchronize()
    nz2 = (key_cache2 != 0).sum().item()
    print(f"原生 triton 写入非零元素: {nz2}")
    if nz2:
        print("slot0 是否等于 k[0]:", torch.equal(key_cache2[0], k[0]))
except Exception as e:
    print("原生实现异常:", type(e).__name__, e)

# 对照：vLLM C++ reshape_and_cache
print("\n--- 对照：vLLM C++ reshape_and_cache (4D 布局) ---")
try:
    import vllm._C
    cache4d = torch.zeros(num_blocks, 2, num_kv_heads, head_size,
                          dtype=torch.bfloat16, device=dev)
    k4 = k.unsqueeze(0).repeat(2, 1, 1, 1)  # (2, slots, heads, dim)
    v4 = v.unsqueeze(0).repeat(2, 1, 1, 1)
    vllm._C.reshape_and_cache(k4, v4, cache4d, slot_mapping,
                              "auto", None, None)
    torch.cuda.synchronize()
    nz3 = (cache4d != 0).sum().item()
    print(f"C++ reshape_and_cache 写入非零元素: {nz3}")
except Exception as e:
    print("C++ 实现异常:", type(e).__name__, e)
