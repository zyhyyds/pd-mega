"""PD 分离 — P 节点（prefill）。

用法:
  HIP_VISIBLE_DEVICES=0,...,7 python3 pd_node_p.py --port 9100 --prompt "..." [--peer-host <D节点IP>]

流程: 加载模型 → prefill(prompt) → dump KV(+first_token 元数据) → serve 等待 D 节点拉取。
"""
import argparse
import time

import torch
from transformers import AutoTokenizer

import kv_transport as kvt
import v4_loader

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=9100)
ap.add_argument("--prompt", type=str, default="The capital of France is")
ap.add_argument("--host", type=str, default="0.0.0.0")
ap.add_argument("--dump-only", action="store_true")
args = ap.parse_args()

v4_loader.apply_patches()
tok = AutoTokenizer.from_pretrained(v4_loader.MODEL, trust_remote_code=True)
model, shards, cfg = v4_loader.load_model()
v4_loader.wrap_move(model)
model.eval()
print("[P] ready", flush=True)

ids = tok(args.prompt, return_tensors="pt").input_ids.to("cuda:0")
with torch.no_grad():
    torch.cuda.synchronize()
    t1 = time.time()
    out = model(input_ids=ids, use_cache=True)
    torch.cuda.synchronize()
    t_prefill = time.time() - t1
    first_new = out.logits[:, -1].argmax(dim=-1, keepdim=True)
cache = out.past_key_values
print(f"[P] prefill {ids.shape[1]} tokens: {t_prefill:.3f}s, "
      f"first_token={first_new.item()} ({tok.decode(first_new[0])!r})", flush=True)

# dump KV（字段级，含 indexer 状态等所有张量字段）
layers_kv, meta = kvt.dump_cache(cache)
meta["first_token_id"] = int(first_new.item())
meta["prompt_len"] = int(ids.shape[1])
n_bytes = sum(t.numel() * t.element_size() for lv in layers_kv.values() for t in lv.values())
print(f"[P] KV dump: {meta['n_layers']} 层, {n_bytes/1024**2:.1f} MB, "
      f"字段样例: {meta['fields'][0]}", flush=True)

if args.dump_only:
    lay0 = vars(cache.layers[0])
    print(f"[P] DynamicLayer 字段: {[(k, tuple(v.shape), str(v.dtype)) for k, v in lay0.items() if torch.is_tensor(v)]}", flush=True)
    lay5 = vars(cache.layers[5])
    print(f"[P] compress 层(5) 字段: {[(k, tuple(v.shape), str(v.dtype)) for k, v in lay5.items() if torch.is_tensor(v)]}", flush=True)
    print("P_DUMP_DONE", flush=True)
    raise SystemExit(0)

print(f"[P] serve_kv 等待 D 节点 (port {args.port})...", flush=True)
t_send, addr = kvt.serve_kv(args.host, args.port, layers_kv, meta, timeout=3600)
print(f"[P] 已发送给 {addr}: {t_send:.3f}s ({n_bytes/1024**2/max(t_send,1e-6):.0f} MB/s)", flush=True)
print("P_DONE", flush=True)
