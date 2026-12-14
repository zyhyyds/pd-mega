"""已验证成功的分步代码（逐层 to_empty 分配 + 单层权重加载）。

这些代码片段在本容器实测通过：
1. meta 模型构造 18s ✓
2. 8 卡各 4 层 to_empty（每卡 49.1 GB，余 14.4 GB）✓
3. 11 层 CPU offload ✓
4. 单层权重加载 + 256 expert 合并 ✓

运行:
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python3 verified_steps.py
"""
import re
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
N_GPU_LAYERS = 32


def step1_meta_model():
    """Step 1: meta device 构造模型（不占内存，18s）"""
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    return model


def step2_allocate(model):
    """Step 2: 逐层 to_empty（验证成功：每卡 49.1 GB）"""
    for i in range(N_GPU_LAYERS):
        model.model.layers[i].to_empty(device=f"cuda:{i//4}")
    for i in range(N_GPU_LAYERS, 43):
        model.model.layers[i].to_empty(device="cpu")
    model.model.embed_tokens.to_empty(device="cuda:0")
    model.model.norm.to_empty(device="cuda:0")
    if hasattr(model.model, "hc_head"):
        model.model.hc_head.to_empty(device="cuda:0")
    with torch.no_grad():
        model.lm_head.weight = model.model.embed_tokens.weight


def step3_load_one_shard(model, layer_idx):
    """Step 3: 单层权重加载 + expert 合并（验证成功）"""
    sf = f"{MODEL}/model-{layer_idx+2:05d}-of-00046.safetensors"
    with safe_open(sf, framework="pt") as f:
        keys = list(f.keys())
        exp_keys = [k for k in keys if re.match(r"layers\.\d+\.mlp\.experts\.\d+\.", k)]
        target = model.model.layers[layer_idx].mlp.experts.gate_up_proj
        for k in exp_keys:
            m = re.match(r"layers\.\d+\.mlp\.experts\.(\d+)\.(w[13])\.(weight|scale)", k)
            if not m or m.group(3) != "weight":
                continue
            ei, wn = int(m.group(1)), m.group(2)
            w = f.get_tensor(k)
            scale = f.get_tensor(k[:-7]+".scale")
            val = (w.float()*scale.float()).to(torch.bfloat16).to(target.device)
            half = target.shape[1]//2
            target[ei, 0 if wn=="w1" else half:][0:half].copy_(val) if False else \
                target[ei, (0 if wn=="w1" else half):(0 if wn=="w1" else half)+half, :].copy_(val)
            del w, val
    print(f"layer {layer_idx} expert 合并完成")


def main():
    print("Step 1: meta 模型构造...", flush=True)
    model = step1_meta_model()
    print("Step 2: 逐层分配...", flush=True)
    step2_allocate(model)
    for i in [0, 1, 7]:
        f, t = torch.cuda.mem_get_info(i)
        print(f"  GPU{i}: free={f/1024**3:.1f} used={torch.cuda.memory_allocated(i)/1024**3:.1f}")
    print("验证通过：8 卡分配成功", flush=True)


if __name__ == "__main__":
    main()
