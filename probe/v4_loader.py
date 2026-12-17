"""Load the indexed V4-Flash channel-FP8 checkpoint on visible DCUs."""

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

from accelerate import init_empty_weights
from safetensors import safe_open
import torch
import torch.nn.functional as _F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Experts,
    DeepseekV4RotaryEmbedding,
)

MODEL = "/root/llm-models/DeepSeek-V4-Flash-FP8-Channel"
FP8 = torch.float8_e4m3fn
V4_FLASH_8_CARD_RANGES = (
    (0, 5), (5, 10), (10, 15), (15, 20),
    (20, 26), (26, 32), (32, 38), (38, 43),
)
TOP_WEIGHTS = {
    "embed.weight": "model.embed_tokens.weight",
    "head.weight": "lm_head.weight",
    "norm.weight": "model.norm.weight",
    "hc_head_fn": "model.hc_head.hc_fn",
    "hc_head_base": "model.hc_head.hc_base",
    "hc_head_scale": "model.hc_head.hc_scale",
}
EXPERT_KEY = re.compile(r"mlp\.experts\.(\d+)\.w([123])\.(weight|scale)$")
RENAMES = [
    (r"\.attn\.", ".self_attn."), (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.indexer\.compressor\.", ".compressor.indexer."),
    (r"\.indexer\.weights_proj\.", ".compressor.indexer.scorer.weights_proj."),
    (r"\.indexer\.wq_b\.", ".compressor.indexer.q_b_proj."),
    (r"\.wgate\.", ".gate_proj."), (r"\.ape$", ".position_bias"),
    (r"\.ffn\.", ".mlp."), (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_attn_fn$", ".attn_hc.fn"), (r"\.hc_attn_base$", ".attn_hc.base"),
    (r"\.hc_attn_scale$", ".attn_hc.scale"), (r"\.hc_ffn_fn$", ".ffn_hc.fn"),
    (r"\.hc_ffn_base$", ".ffn_hc.base"), (r"\.hc_ffn_scale$", ".ffn_hc.scale"),
    (r"\.attn_sink$", ".sinks"), (r"\.wq_a\.", ".q_a_proj."),
    (r"\.wq_b\.", ".q_b_proj."), (r"\.wkv\.", ".kv_proj."),
    (r"\.wo_a\.", ".o_a_proj."), (r"\.wo_b\.", ".o_b_proj."),
    (r"\.q_norm\.", ".q_a_norm."), (r"\.norm\.", ".kv_norm."),
    (r"\.gate\.bias$", ".gate.e_score_correction_bias"),
    (r"\.shared_experts\.w1\.", ".shared_experts.gate_proj."),
    (r"\.shared_experts\.w2\.", ".shared_experts.down_proj."),
    (r"\.shared_experts\.w3\.", ".shared_experts.up_proj."),
]


def layer_ranges(num_layers, num_devices):
    if num_layers < 1 or num_devices < 1:
        raise ValueError("At least one model layer and one visible DCU are required")
    if (num_layers, num_devices) == (43, 8):
        return V4_FLASH_8_CARD_RANGES
    count = min(num_layers, num_devices)
    return tuple((index * num_layers // count, (index + 1) * num_layers // count)
                 for index in range(count))


def checkpoint_id(model_dir):
    """Identify the config and tensor index shared by a PD pair."""
    root = Path(model_dir)
    inputs = b"\0".join((root / name).read_bytes() for name in
                         ("config.json", "model.safetensors.index.json"))
    return sha256(inputs).hexdigest()


class Checkpoint:
    """Resolve tensors through the index, including weights split across shards."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards = sorted(set(self.index.values()))
        if any(not (self.root / shard).is_file() for shard in self.shards):
            raise FileNotFoundError(f"Checkpoint index references a missing shard under {self.root}")
        self.layer_keys = {}
        for key in self.index:
            match = re.match(r"layers\.(\d+)\.", key)
            if match:
                self.layer_keys.setdefault(int(match[1]), []).append(key)

    def read(self, key, opened, stack):
        shard = self.index[key]
        if shard not in opened:
            opened[shard] = stack.enter_context(safe_open(self.root / shard, framework="pt"))
        return opened[shard].get_tensor(key)


def _copy_tensor(target, source, key):
    if source.shape != target.shape:
        raise ValueError(f"{key}: checkpoint shape {source.shape} != model shape {target.shape}")
    if target.dtype == source.dtype == FP8:
        target.view(torch.uint8).copy_(source.view(torch.uint8))
    else:
        target.copy_(source)


def _layer_weight_name(key):
    name = "." + key.split(".", 2)[2]
    for pattern, replacement in RENAMES:
        name = re.sub(pattern, replacement, name)
    return name[1:]


def _prepare_expert_weights(expert):
    for name in ("gate_up_proj", "down_proj"):
        shape = getattr(expert, name).shape
        setattr(expert, name, torch.nn.Parameter(torch.empty(shape, device="meta", dtype=FP8)))
    for name, weight in (("gate_up_scale", expert.gate_up_proj), ("down_scale", expert.down_proj)):
        shape = (*weight.shape[:2], 1)
        setattr(expert, name, torch.nn.Parameter(torch.empty(shape, device="meta", dtype=torch.float32)))


def _load_layer(layer, checkpoint, layer_index):
    tensors = layer.state_dict(keep_vars=True)
    expert = layer.mlp.experts
    i = expert.down_proj.shape[-1]
    seen = set()
    packed = set()
    with ExitStack() as stack:
        opened = {}
        for key in checkpoint.layer_keys.get(layer_index, ()):
            name = _layer_weight_name(key)
            match = EXPERT_KEY.fullmatch(name)
            if match:
                slot, projection = int(match[1]), int(match[2])
                kind = match[3]
                if slot >= expert.num_experts:
                    raise ValueError(f"Unexpected expert index in {key}")
                if projection == 2:
                    target = (expert.down_proj if kind == "weight" else expert.down_scale)[slot]
                else:
                    tensor = expert.gate_up_proj if kind == "weight" else expert.gate_up_scale
                    start = 0 if projection == 1 else i
                    target = tensor[slot, start:start + i]
                source = checkpoint.read(key, opened, stack)
                if kind == "weight" and source.dtype != FP8:
                    raise ValueError(f"{key}: expected FP8 expert weights, got {source.dtype}")
                _copy_tensor(target, source, key)
                packed.add((slot, projection, kind))
                continue
            if name not in tensors:
                if key.endswith(".scale") and key.removesuffix(".scale") + ".weight" in checkpoint.index:
                    continue
                raise ValueError(f"Unmapped checkpoint tensor: {key} ({name})")
            source = checkpoint.read(key, opened, stack)
            if source.dtype == FP8:
                scale = checkpoint.read(key.removesuffix(".weight") + ".scale", opened, stack)
                source = source.float() * scale.float().reshape(-1, 1)
            _copy_tensor(tensors[name], source, key)
            seen.add(name)
    required = tensors.keys() - {
        "mlp.experts.gate_up_proj", "mlp.experts.down_proj",
        "mlp.experts.gate_up_scale", "mlp.experts.down_scale",
    }
    if missing := sorted(required - seen):
        raise ValueError(f"Layer {layer_index} has unloaded tensors: {', '.join(missing)}")
    if len(packed) != expert.num_experts * 6:
        raise ValueError(f"Layer {layer_index} has incomplete packed expert weights")


def _load_top(model, checkpoint, config, device):
    for module in (model.model.embed_tokens, model.model.norm, model.model.hc_head):
        module.to_empty(device=device)
    model.model.rotary_emb = DeepseekV4RotaryEmbedding(config, device=device)
    if not config.tie_word_embeddings:
        model.lm_head.to_empty(device=device)
    with ExitStack() as stack:
        opened = {}
        for key, name in TOP_WEIGHTS.items():
            if key == "head.weight" and config.tie_word_embeddings:
                continue
            target = model.get_parameter(name)
            _copy_tensor(target, checkpoint.read(key, opened, stack), key)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight


def apply_patches():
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

    DeepseekV4Experts.forward = _experts_forward_fp8


@torch.no_grad()
def load_model(model_dir=MODEL):
    """Load checkpoint tensors onto the visible DCUs in contiguous layer groups."""
    started = perf_counter()
    checkpoint = Checkpoint(model_dir)
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    if cfg.model_type != "deepseek_v4":
        raise ValueError(f"Expected a DeepSeek-V4 checkpoint, got {cfg.model_type}")
    ranges = layer_ranges(cfg.num_hidden_layers, torch.cuda.device_count())
    devices = [torch.device("cuda", index) for index in range(len(ranges))]
    # The DCU runtime can fail on its first large allocation without a warmup.
    for device in devices:
        torch.zeros(1024, device=device)
        torch.cuda.synchronize(device)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg)
    for layer in model.model.layers:
        _prepare_expert_weights(layer.mlp.experts)
    for device, (start, end) in zip(devices, ranges):
        for index in range(start, end):
            layer = model.model.layers[index]
            layer.to_empty(device=device)
            # to_empty discards non-persistent RoPE buffers, which are absent from the index.
            for module in list(layer.modules()):
                if isinstance(getattr(module, "rotary_emb", None), DeepseekV4RotaryEmbedding):
                    module.rotary_emb = DeepseekV4RotaryEmbedding(cfg, device=device)
            _load_layer(layer, checkpoint, index)
        torch.cuda.synchronize(device)
        print(f"  {device}: layers {start}-{end - 1} {perf_counter() - started:.1f}s", flush=True)
    _load_top(model, checkpoint, cfg, devices[0])
    torch.cuda.synchronize(devices[0])
    print(f"[load] complete {perf_counter() - started:.1f}s", flush=True)
    return model, [str(checkpoint.root / shard) for shard in checkpoint.shards], cfg


def wrap_move(model):
    """Move inputs to the owning device at each layer boundary."""

    def to_device(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, (tuple, list)):
            return type(value)(to_device(item, device) for item in value)
        if isinstance(value, dict):
            return {key: to_device(item, device) for key, item in value.items()}
        return value

    def wrap(module, device):
        original = module.forward

        def forward(*args, **kwargs):
            moved_args = tuple(to_device(value, device) for value in args)
            moved_kwargs = {key: to_device(value, device) for key, value in kwargs.items()}
            return original(*moved_args, **moved_kwargs)

        module.forward = forward

    for layer in model.model.layers:
        wrap(layer, next(layer.parameters()).device)
    primary = model.model.embed_tokens.weight.device
    for module in (model.model.norm, model.model.hc_head, model.model.rotary_emb):
        wrap(module, primary)


def load_inference(model_dir=MODEL):
    """Prepare the model and tokenizer used by the V4 inference probes."""
    apply_patches()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model, _, config = load_model(model_dir)
    wrap_move(model)
    return model.eval(), tokenizer, config
