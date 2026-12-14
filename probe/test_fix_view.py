"""验证修复方案：把 3D cache view reshape 成 4D [blocks, pages, heads, dim]。"""
import torch

from vllm_hcu.v1.attention.backends.fa_utils import reshape_and_cache_flash

dev = "cuda:0"
num_blocks, block_size, num_kv_heads, head_size = 8, 16, 4, 128
num_slots = 5

# 模拟真实 KV cache：unbind 后 3D (blocks, pages, heads*dim)
kv_cache = torch.zeros(num_blocks, 2, block_size, num_kv_heads * head_size,
                       dtype=torch.bfloat16, device=dev)
k3, v3 = kv_cache.unbind(1)
print(f"unbind 后: {tuple(k3.shape)} (期望 3D)")

k = torch.randn(num_slots, num_kv_heads, head_size,
                dtype=torch.bfloat16, device=dev)
v = torch.randn(num_slots, num_kv_heads, head_size,
                dtype=torch.bfloat16, device=dev)
slot_mapping = torch.arange(num_slots, dtype=torch.int64, device=dev)

# 方案 A: 直接 4D view (假设 contiguous)
k4 = k3.view(num_blocks, block_size, num_kv_heads, head_size)
v4 = v3.view(num_blocks, block_size, num_kv_heads, head_size)
print(f"reshape 后: {tuple(k4.shape)} contiguous={k4.is_contiguous()}")

try:
    reshape_and_cache_flash(k, v, k4, v4, slot_mapping, "auto", torch.tensor(1.0, device=dev), torch.tensor(1.0, device=dev))
    torch.cuda.synchronize()
    nz = (k4 != 0).sum().item()
    nzv = (v4 != 0).sum().item()
    print(f"[OK] 写入成功: key 非零={nz} (期望 {num_slots*num_kv_heads*head_size}), "
          f"value 非零={nzv}")
    if nz:
        print(f"slot0 匹配: {torch.equal(k4[0,0], k[0])}")
        print(f"  k4[0,0,:4]={k4[0,0].flatten()[:4].tolist()}")
        print(f"  k[0,:4]   ={k[0].flatten()[:4].tolist()}")
except Exception as e:
    print(f"[FAIL] 4D 仍然失败: {type(e).__name__}: {e}")

# 方案 B: 如果 view 不 contiguous，用 reshape
print("\n--- 方案 B: .reshape() 强制 contiguous ---")
k4b = k3.reshape(num_blocks, block_size, num_kv_heads, head_size)
v4b = v3.reshape(num_blocks, block_size, num_kv_heads, head_size)
try:
    reshape_and_cache_flash(k, v, k4b, v4b, slot_mapping, "auto", torch.tensor(1.0, device=dev), torch.tensor(1.0, device=dev))
    torch.cuda.synchronize()
    print(f"[OK] reshape 写入成功: key 非零={(k4b!=0).sum().item()}")
except Exception as e:
    print(f"[FAIL] reshape: {type(e).__name__}: {e}")
