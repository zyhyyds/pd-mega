"""平台级 KV cache 检查：transformers 路径下 KV cache 是否有实际内容。"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/llm-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda:0").eval()

ids = tok("The capital of France is", return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    out = model(input_ids=ids, use_cache=True)

pkv = out.past_key_values
print("past_key_values 类型:", type(pkv).__name__)

# 兼容 transformers 5.x 的 DynamicCache
if hasattr(pkv, "layers"):
    layers = pkv.layers
    print(f"层数: {len(layers)}")
    for i, l in enumerate(layers[:3]):
        k, v = l.keys, l.values
        print(f"  layer{i}: keys.shape={tuple(k.shape)} "
              f"absmax={k.abs().max().item():.6g} "
              f"v_absmax={v.abs().max().item():.6g} "
              f"全零={bool(k.abs().max().item() == 0)}")
else:
    for i, (k, v) in enumerate(list(pkv)[:3]):
        print(f"  layer{i}: {tuple(k.shape)} absmax={k.abs().max().item():.6g}")

# 增量 decode：验证 cache 真的被复用
with torch.no_grad():
    nxt = tok(" Paris", return_tensors="pt").input_ids.cuda()
    out2 = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
seq2 = out2.past_key_values
if hasattr(seq2, "layers"):
    l0 = seq2.layers[0]
    print(f"\n增量后 layer0: keys.shape={tuple(l0.keys.shape)} "
          f"absmax={l0.keys.abs().max().item():.6g}")
    print("缓存长度从", pkv.layers[0].keys.shape[0], "增长到",
          l0.keys.shape[0])
else:
    print("\n增量后 layer0:", tuple(list(seq2)[0][0].shape))

# 数值健全性：对比无 cache 的输出
with torch.no_grad():
    out_nc = model(input_ids=nxt, use_cache=False)
print("增量 logits[0,:5] (有cache):", out2.logits[0, -1, :5].tolist())
print("增量 logits[0,:5] (无cache):", out_nc.logits[0, -1, :5].tolist())
