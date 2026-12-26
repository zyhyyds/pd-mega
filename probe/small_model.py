"""Load a 3-layer real-weight DeepSeek-V4 subset (sliding + CSA + HCA).

Used as the single-DCU middle tier between single-kernel unit checks and the
8-DCU full-model benchmarks. Only selected layers are materialized on one
device; the checkpoint index and tensor-format validation are shared with
``v4_loader``.
"""

from copy import deepcopy
from time import perf_counter

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryEmbedding

import v4_loader

LAYER_KINDS = ("sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention")


def pick_layers(config):
    """Pick the first layer of each attention/compressor type."""
    picked = {}
    for index, kind in enumerate(config.layer_types):
        picked.setdefault(kind, index)
    missing = [kind for kind in LAYER_KINDS if kind not in picked]
    if missing:
        raise ValueError(f"Model is missing layer types: {', '.join(missing)}")
    return tuple(picked[kind] for kind in LAYER_KINDS)


@torch.no_grad()
def load_small_model(model_dir=v4_loader.MODEL, layer_indices=None, device=None):
    """Materialize selected V4 decoder layers with real checkpoint weights on one DCU."""
    started = perf_counter()
    device = torch.device(device or "cuda:0")
    v4_loader.apply_patches()
    checkpoint = v4_loader.Checkpoint(model_dir)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    if config.model_type != "deepseek_v4":
        raise ValueError(f"Expected a DeepSeek-V4 checkpoint, got {config.model_type}")
    layer_indices = tuple(pick_layers(config) if layer_indices is None else layer_indices)
    if not layer_indices:
        raise ValueError("At least one decoder layer index is required")

    small_config = deepcopy(config)
    small_config.num_hidden_layers = len(layer_indices)
    small_config.layer_types = [config.layer_types[index] for index in layer_indices]
    small_config.mlp_layer_types = [config.mlp_layer_types[index] for index in layer_indices]

    torch.zeros(1024, device=device)
    torch.cuda.synchronize(device)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(small_config)
    for layer in model.model.layers:
        v4_loader._prepare_expert_weights(layer.mlp.experts)
    for output_index, source_index in enumerate(layer_indices):
        layer = model.model.layers[output_index]
        layer.to_empty(device=device)
        for module in list(layer.modules()):
            if isinstance(getattr(module, "rotary_emb", None), DeepseekV4RotaryEmbedding):
                module.rotary_emb = DeepseekV4RotaryEmbedding(small_config, device=device)
        v4_loader._load_layer(layer, checkpoint, source_index)
        torch.cuda.synchronize(device)
    v4_loader._load_top(model, checkpoint, small_config, device)
    torch.cuda.synchronize(device)
    v4_loader.wrap_move(model)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    print(
        f"[small] layers={list(layer_indices)} types={small_config.layer_types} "
        f"loaded in {perf_counter() - started:.1f}s",
        flush=True,
    )
    return model, tokenizer, small_config
