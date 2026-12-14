"""PD 分离机制验证（7B 快速版）。

流程：P(cuda:0) prefill → KV 导出 → CPU 中转 → D(cuda:1) 导入 → 续写 decode
验证：transformers DynamicCache 的导出/导入 API 与续写正确性。
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = "/root/llm-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
PROMPT = "The capital of France is"

tok = AutoTokenizer.from_pretrained(M)
ids = tok(PROMPT, return_tensors="pt").input_ids

print("=== 加载 P 实例 (cuda:0) ===", flush=True)
p_model = AutoModelForCausalLM.from_pretrained(
    M, dtype=torch.bfloat16).to("cuda:0").eval()
print("=== 加载 D 实例 (cuda:1) ===", flush=True)
d_model = AutoModelForCausalLM.from_pretrained(
    M, dtype=torch.bfloat16).to("cuda:1").eval()

# ---- 1) 基线：单实例连续生成（P 实例 prefill+decode 一体）----
with torch.no_grad():
    torch.cuda.synchronize(0)
    t1 = time.time()
    ref = p_model.generate(ids.to("cuda:0"), max_new_tokens=16, do_sample=False)
    torch.cuda.synchronize(0)
    t_baseline = time.time() - t1
print(f"[基线] 单实例 prefill+decode 16 tokens: {t_baseline:.2f}s", flush=True)
print(f"[基线] 输出: {tok.decode(ref[0][ids.shape[1]:])!r}", flush=True)

# ---- 2) P 实例 prefill，导出 KV ----
with torch.no_grad():
    torch.cuda.synchronize(0)
    t1 = time.time()
    out = p_model(ids.to("cuda:0"), use_cache=True)
    t_prefill = time.time() - t1
    cache = out.past_key_values
    torch.cuda.synchronize(0)
print(f"[P] prefill: {t_prefill:.3f}s, cache 类型: {type(cache).__name__}", flush=True)

# transformers 5.20: DynamicCache.layers[i] -> DynamicLayer(.keys/.values)
kv_pairs = [(l.keys, l.values) for l in cache.layers]
n_layers = len(kv_pairs)
k0 = kv_pairs[0][0]
print(f"[P] {n_layers} 层 KV, 每层 shape={tuple(k0.shape)} dtype={k0.dtype}, "
      f"设备样例={kv_pairs[0][0].device}", flush=True)

# ---- 3) KV 导出（GPU0 → CPU）----
t1 = time.time()
kv_cpu = [(k.to("cpu"), v.to("cpu")) for k, v in kv_pairs]
torch.cuda.synchronize()
t_export = time.time() - t1
kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size()
               for k, v in kv_cpu)
print(f"[传输1] KV→CPU: {t_export:.3f}s, 总量 {kv_bytes/1024**2:.1f} MB", flush=True)

# ---- 4) 传输到 D 的卡（CPU → cuda:1）----
t1 = time.time()
kv_d = [(k.to("cuda:1"), v.to("cuda:1")) for k, v in kv_cpu]
torch.cuda.synchronize(1)
t_transfer = time.time() - t1
print(f"[传输2] CPU→cuda:1: {t_transfer:.3f}s "
      f"({kv_bytes/1024**2/max(t_transfer,1e-6):.0f} MB/s)", flush=True)

# ---- 5) D 实例导入 KV，续写 decode ----
from transformers import DynamicCache
# D 侧：先 dummy forward 初始化 cache 层结构，再逐层替换为 P 的真 KV
with torch.no_grad():
    dout0 = d_model(ids[:, :1].to("cuda:1"), use_cache=True)
d_cache = dout0.past_key_values
for i, (k, v) in enumerate(kv_d):
    dl = d_cache.layers[i]
    dl.keys = k
    dl.values = v
    dl.is_initialized = True
    dl.dtype = k.dtype
    dl.device = k.device

# 标准衔接：P prefill 后 argmax 出第一个新 token，随 KV 一起传给 D
first_new = out.logits[:, -1].argmax(dim=-1, keepdim=True).to("cuda:1")
with torch.no_grad():
    torch.cuda.synchronize(1)
    t1 = time.time()
    dout = d_model.generate(
        input_ids=first_new,
        past_key_values=d_cache,
        attention_mask=torch.ones(1, ids.shape[1], device="cuda:1", dtype=torch.long),
        max_new_tokens=15,
        do_sample=False,
    )
    torch.cuda.synchronize(1)
    t_decode = time.time() - t1
n_new = dout.shape[1]
print(f"[D] decode {n_new} tokens: {t_decode:.2f}s = {n_new/t_decode:.2f} tok/s", flush=True)

# ---- 6) 正确性：PD 流程输出 vs 单实例输出 ----
# 完整输出 = prompt + P 生成的首 token + D 续写
pd_text = tok.decode(torch.cat([ids.to("cuda:1"), dout], dim=1)[0])
base_text = tok.decode(ref[0])
print(f"[PD]  输出: {pd_text!r}", flush=True)
print(f"[基线] 输出: {base_text!r}", flush=True)
match = pd_text == base_text
print(f"[校验] PD == 基线: {match}", flush=True)

print(f"""
=== 分段耗时 ===
prefill(P):    {t_prefill:.3f}s
KV→CPU:        {t_export:.3f}s
CPU→D卡:       {t_transfer:.3f}s
decode(D):     {t_decode:.2f}s ({n_new/t_decode:.2f} tok/s)
PD 端到端:     {t_prefill+t_export+t_transfer+t_decode:.2f}s
单实例基线:    {t_baseline:.2f}s
""", flush=True)
print("PD_PROTO_DONE", flush=True)
