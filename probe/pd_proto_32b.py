"""PD 分离原型（32B 双实例版）。

P 实例：GPU0-3（device_map pipeline 分片）处理 prefill
D 实例：GPU4-7 同模型，导入 KV 后 decode
KV：64 层，P 侧分布 4 卡 → 收集 CPU → 分发到 D 各层所在卡
输出校验：PD 结果 vs 单实例基线
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = "/root/llm-models/deepseek-r1/DeepSeek-R1-Distill-Qwen-32B"
PROMPT = "The capital of France is"
N_NEW = 16

tok = AutoTokenizer.from_pretrained(M)
ids = tok(PROMPT, return_tensors="pt").input_ids

mm_p = {0: "15.5GiB", 1: "15.5GiB", 2: "15.5GiB", 3: "15.5GiB",
        4: "0GiB", 5: "0GiB", 6: "0GiB", 7: "0GiB", "cpu": "3GiB"}
mm_d = {0: "0GiB", 1: "0GiB", 2: "0GiB", 3: "0GiB",
        4: "15.5GiB", 5: "15.5GiB", 6: "15.5GiB", 7: "15.5GiB", "cpu": "3GiB"}

print("=== 加载 P 实例 (GPU0-3) ===", flush=True)
t0 = time.time()
p_model = AutoModelForCausalLM.from_pretrained(
    M, dtype=torch.bfloat16, device_map="auto", max_memory=mm_p).eval()
print(f"P 加载 {time.time()-t0:.0f}s, 设备分布: {set(p_model.hf_device_map.values())}", flush=True)
print("=== 加载 D 实例 (GPU4-7) ===", flush=True)
t1 = time.time()
d_model = AutoModelForCausalLM.from_pretrained(
    M, dtype=torch.bfloat16, device_map="auto", max_memory=mm_d).eval()
print(f"D 加载 {time.time()-t1:.0f}s, 设备分布: {set(d_model.hf_device_map.values())}", flush=True)

d_first_dev = "cuda:4"  # D 实例输入设备（device_map 最小卡）

# ---- 基线：P 实例连续 prefill+decode ----
with torch.no_grad():
    torch.cuda.synchronize(0)
    tb = time.time()
    ref = p_model.generate(ids.to("cuda:0"), max_new_tokens=N_NEW, do_sample=False)
    torch.cuda.synchronize(0)
    t_baseline = time.time() - tb
print(f"[基线] 单实例 {N_NEW} tokens: {t_baseline:.2f}s", flush=True)

# ---- P prefill ----
with torch.no_grad():
    torch.cuda.synchronize()
    t1 = time.time()
    out = p_model(ids.to("cuda:0"), use_cache=True)
    t_prefill = time.time() - t1
    first_new = out.logits[:, -1].argmax(dim=-1, keepdim=True)
cache = out.past_key_values
n_layers = len(cache.layers)
print(f"[P] prefill: {t_prefill:.3f}s, {n_layers} 层", flush=True)

# ---- KV 导出（P 的 4 张卡 → CPU）----
t1 = time.time()
kv_cpu = [(l.keys.to("cpu"), l.values.to("cpu")) for l in cache.layers]
torch.cuda.synchronize()
t_export = time.time() - t1
kv_bytes = sum(k.numel()*k.element_size() + v.numel()*v.element_size() for k, v in kv_cpu)
print(f"[传输1] KV→CPU: {t_export:.3f}s, {kv_bytes/1024**2:.1f} MB", flush=True)

# ---- CPU → D 的卡（分发到 D 各层所在设备）----
def d_layer_device(i):
    p = d_model.model.layers[i]
    return next(p.parameters()).device

t1 = time.time()
kv_d = []
for i, (k, v) in enumerate(kv_cpu):
    dev = d_layer_device(i)
    kv_d.append((k.to(dev), v.to(dev)))
torch.cuda.synchronize()
t_transfer = time.time() - t1
print(f"[传输2] CPU→D 各层卡: {t_transfer:.3f}s "
      f"({kv_bytes/1024**2/max(t_transfer,1e-6):.0f} MB/s)", flush=True)

# ---- D dummy forward 初始化 cache，逐层替换 ----
with torch.no_grad():
    d0 = d_model(ids[:, :1].to(d_first_dev), use_cache=True)
d_cache = d0.past_key_values
for i, (k, v) in enumerate(kv_d):
    dl = d_cache.layers[i]
    dl.keys = k
    dl.values = v
    dl.is_initialized = True
    dl.dtype = k.dtype
    dl.device = k.device

# ---- D decode ----
with torch.no_grad():
    torch.cuda.synchronize()
    t1 = time.time()
    dout = d_model.generate(
        input_ids=first_new.to(d_first_dev),
        past_key_values=d_cache,
        attention_mask=torch.ones(1, ids.shape[1], device=d_first_dev, dtype=torch.long),
        max_new_tokens=N_NEW - 1,
        do_sample=False,
    )
    torch.cuda.synchronize()
    t_decode = time.time() - t1
n_new = dout.shape[1]
print(f"[D] decode {n_new} tokens: {t_decode:.2f}s = {n_new/t_decode:.2f} tok/s", flush=True)

pd_text = tok.decode(torch.cat([ids.to(d_first_dev), dout], dim=1)[0])
base_text = tok.decode(ref[0])
match = pd_text == base_text
print(f"[PD]  输出: {pd_text[:120]!r}", flush=True)
print(f"[基线] 输出: {base_text[:120]!r}", flush=True)
print(f"[校验] PD == 基线: {match}", flush=True)

e2e = t_prefill + t_export + t_transfer + t_decode
print(f"""
=== 分段耗时 ===
prefill(P, GPU0-3):   {t_prefill:.3f}s
KV→CPU:               {t_export:.3f}s ({kv_bytes/1024**2:.1f} MB)
CPU→D(GPU4-7):        {t_transfer:.3f}s
decode(D, GPU4-7):    {t_decode:.2f}s ({n_new/t_decode:.2f} tok/s)
PD 端到端:            {e2e:.2f}s
单实例基线:           {t_baseline:.2f}s
""", flush=True)
print("PD_32B_DONE", flush=True)
