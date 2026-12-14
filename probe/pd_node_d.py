"""PD 分离 — D 节点（decode）。

用法:
  HIP_VISIBLE_DEVICES=0,...,7 python3 pd_node_d.py --peer-host <P节点IP> --port 9100 [--new-tokens 16]

流程: 加载模型 → 连接 P 节点拉取 KV → restore 到各层所在卡 → generate 续写。
"""
import argparse
import time

import torch
from transformers import AutoTokenizer

import kv_transport as kvt
import v4_loader

ap = argparse.ArgumentParser()
ap.add_argument("--peer-host", type=str, required=True)
ap.add_argument("--port", type=int, default=9100)
ap.add_argument("--new-tokens", type=int, default=16)
args = ap.parse_args()

v4_loader.apply_patches()
tok = AutoTokenizer.from_pretrained(v4_loader.MODEL, trust_remote_code=True)
model, shards, cfg = v4_loader.load_model()
v4_loader.wrap_move(model)
model.eval()
print("[D] ready", flush=True)

print(f"[D] 连接 P 节点 {args.peer_host}:{args.port}（加载完成后轮询重试）...", flush=True)
for attempt in range(120):
    try:
        t1 = time.time()
        layers_kv, meta = kvt.fetch_kv(args.peer_host, args.port)
        break
    except (ConnectionRefusedError, OSError, ConnectionError) as e:
        print(f"[D] 第 {attempt+1} 次连接失败（P 未就绪），15s 后重试: {type(e).__name__}", flush=True)
        time.sleep(15)
else:
    raise SystemExit("[D] 连接 P 失败")
t_recv = time.time() - t1
kv_bytes = sum(t.numel() * t.element_size() for lv in layers_kv.values() for t in lv.values())
first_tok = meta["first_token_id"]
plen = meta["prompt_len"]
print(f"[D] KV 接收: {t_recv:.3f}s ({kv_bytes/1024**2/max(t_recv,1e-6):.0f} MB/s), "
      f"first_token={first_tok} ({tok.decode([first_tok])!r}), prompt_len={plen}", flush=True)

# 分发 KV 到 D 侧各层所在卡
def layer_dev(i):
    return next(model.model.layers[i].parameters()).device

t1 = time.time()
for i, lay_kv in layers_kv.items():
    dev = layer_dev(i)
    for fname, cpu_t in lay_kv.items():
        layers_kv[i][fname] = cpu_t.to(dev)
torch.cuda.synchronize()
t_dist = time.time() - t1
print(f"[D] KV 分发到各层卡: {t_dist:.3f}s", flush=True)

# D dummy forward：用 plen 个 token 初始化（sliding 层 mask 尺寸须与真实 KV 对齐）
first_tok_ids = torch.tensor([[first_tok]], device="cuda:0")
dummy_ids = torch.zeros(1, plen, device="cuda:0", dtype=torch.long)
with torch.no_grad():
    d0 = model(input_ids=dummy_ids, use_cache=True)
d_cache = d0.past_key_values
assert len(d_cache.layers) == len(layers_kv), \
    f"层数不匹配: cache={len(d_cache.layers)} vs KV={len(layers_kv)}"

# 逐层替换为 P 的 KV（prompt_len 长度）
t1 = time.time()
for i, lay_kv in layers_kv.items():
    dl = d_cache.layers[i]
    for fname, t in lay_kv.items():
        setattr(dl, fname, t)
    if "keys" in lay_kv:
        dl.is_initialized = True
        dl.dtype = lay_kv["keys"].dtype
        dl.device = lay_kv["keys"].device
torch.cuda.synchronize()
print(f"[D] cache restore: {time.time()-t1:.3f}s "
      f"(seq_len={d_cache.get_seq_length()})", flush=True)

# decode 续写
with torch.no_grad():
    torch.cuda.synchronize()
    t1 = time.time()
    dout = model.generate(
        input_ids=first_tok_ids,
        past_key_values=d_cache,
        attention_mask=torch.ones(1, plen, device="cuda:0", dtype=torch.long),
        max_new_tokens=args.new_tokens,
        do_sample=False,
    )
    torch.cuda.synchronize()
    t_decode = time.time() - t1
n_new = dout.shape[1]
full_text = tok.decode(dout[0])
print(f"[D] decode {n_new} tokens: {t_decode:.2f}s = {n_new/t_decode:.2f} tok/s", flush=True)
print(f"[D] 续写: {full_text[:300]!r}", flush=True)

e2e_note = "PD 端到端 = P prefill + 传输 + D decode（P/D 两侧日志分别记录）"
print(f"[D] {e2e_note}", flush=True)
print("D_DONE", flush=True)
