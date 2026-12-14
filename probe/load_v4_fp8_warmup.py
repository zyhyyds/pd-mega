import torch, time, glob, re
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
MODEL='/root/llm-models/DeepSeek-V4-Flash-FP8-Channel'
FP8=torch.float8_e4m3fn
# 关键修复：先在每张卡上用小张量初始化 HIP context，再做大块分配
for d in range(8):
    _w = torch.zeros(1024, device=f'cuda:{d}')
    torch.cuda.synchronize(d)
print('8 卡 context 预热完成', flush=True)

# === Expert 按需反量化 patch（grouped_mm 不支持 FP8）===
import torch.nn.functional as _F
def _experts_forward_fp8(self, hidden_states, top_k_index, top_k_weights):
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = _F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(mask[expert_idx])
        gu = (self.gate_up_proj[expert_idx].float()
              * self.gate_up_scale[expert_idx].float()).to(hidden_states.dtype)
        dn = (self.down_proj[expert_idx].float()
              * self.down_scale[expert_idx].float()).to(hidden_states.dtype)
        gate_up = _F.linear(hidden_states[token_idx].to(gu.dtype), gu)
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        act = _F.silu(gate) * up
        cur = _F.linear(act, dn) * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, cur.to(final.dtype))
    return final

from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts
DeepseekV4Experts.forward = _experts_forward_fp8
print('[patch] Expert forward -> on-demand dequant', flush=True)

cfg=AutoConfig.from_pretrained(MODEL,trust_remote_code=True)
with init_empty_weights(): m=AutoModelForCausalLM.from_config(cfg,trust_remote_code=True)
for layer in m.model.layers:
    e=layer.mlp.experts
    gu,dn=e.gate_up_proj,e.down_proj
    e.gate_up_proj=torch.nn.Parameter(torch.empty(gu.shape,dtype=FP8,device='meta'))
    e.down_proj=torch.nn.Parameter(torch.empty(dn.shape,dtype=FP8,device='meta'))
    e.gate_up_scale=torch.nn.Parameter(torch.empty((e.num_experts,gu.shape[1],1),dtype=torch.float32,device='meta'))
    e.down_scale=torch.nn.Parameter(torch.empty((e.num_experts,dn.shape[1],1),dtype=torch.float32,device='meta'))
shards=sorted(glob.glob(MODEL+'/*.safetensors'))
t0=time.time()
for i in range(32):
    g=i//4
    layer=m.model.layers[i]
    layer.to_empty(device=f'cuda:{g}')
    sf=shards[i+1]
    with safe_open(sf,framework='pt') as f:
        keys=set(f.keys())
        e=layer.mlp.experts
        for k in keys:
            mm=re.match(r'layers\.\d+\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)',k)
            if not mm: continue
            ei,wn,kind=int(mm.group(1)),mm.group(2),mm.group(3)
            if ei>=e.num_experts: continue
            t=f.get_tensor(k)
            with torch.no_grad():
                if kind=='scale':
                    sv=t.float().reshape(-1)
                    if wn=='w2': e.down_scale[ei,:sv.numel(),0].copy_(sv)
                    else:
                        half=e.gate_up_scale.shape[1]//2; col=0 if wn=='w1' else half
                        e.gate_up_scale[ei,col:col+sv.numel(),0].copy_(sv)
                else:
                    if wn in ('w1','w3'):
                        half=e.gate_up_proj.shape[1]//2; col=0 if wn=='w1' else half
                        e.gate_up_proj[ei,col:col+half,:].copy_(t)
                    else: e.down_proj[ei].copy_(t)
    if i%4==3:
        torch.cuda.synchronize(g)
        print(f'GPU{g} 4层填充完成 used={torch.cuda.memory_allocated(g)/1024**3:.1f}GB {time.time()-t0:.0f}s',flush=True)
print('SUCCESS',flush=True)

# === 顶层模块 + 生成 ===
import time as _time
m.model.embed_tokens.to_empty(device='cuda:0')
m.model.norm.to_empty(device='cuda:0')
if hasattr(m.model, 'hc_head'):
    m.model.hc_head.to_empty(device='cuda:0')
with torch.no_grad():
    m.lm_head.weight = m.model.embed_tokens.weight
for i in range(8):
    f,t=torch.cuda.mem_get_info(i)
    print(f'GPU{i}: used={(t-f)/1024**3:.1f}GB free={f/1024**3:.1f}GB',flush=True)
print('顶层模块就绪', flush=True)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
m.eval()
ids = tok('The capital of France is', return_tensors='pt').input_ids.to('cuda:0')
print(f'生成 prompt={ids.shape[1]}', flush=True)
t1 = _time.time()
with torch.no_grad():
    out = m.generate(ids, max_new_tokens=16, do_sample=False)
text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
print(f'OUTPUT: {text[:300]!r}', flush=True)
print(f'生成 {_time.time()-t1:.1f}s', flush=True)
print('ALL SUCCESS', flush=True)
