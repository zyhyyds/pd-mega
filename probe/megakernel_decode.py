"""Load and select the gfx936 single-token FP8 MoE kernel for inference probes."""

from contextlib import contextmanager

import torch
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

from hip_extension import load_extension


class MegakernelDecode:
    def __init__(self):
        self.extension = load_extension("pd_moe_megakernel", "bindings_mega.hip", "moe_megakernel.hip")
        self.workspaces = {}
        self.grids = {}
        self.calls = 0
        self.layers = set()

    def __call__(self, expert, hidden_states, top_k_index, top_k_weights):
        device = hidden_states.device
        x = hidden_states.to(torch.bfloat16).contiguous()
        indices = top_k_index.to(torch.int32).contiguous()
        weights = top_k_weights.to(torch.float32).contiguous()
        routes = indices.numel()
        intermediate = expert.down_proj.size(2)
        hidden = x.size(1)
        stream = torch.cuda.current_stream(device).cuda_stream
        key = (device, stream, routes, intermediate, hidden)
        if key not in self.workspaces:
            self.workspaces[key] = (
                torch.empty((routes, intermediate), dtype=torch.float32, device=device),
                torch.empty((routes, hidden), dtype=torch.float32, device=device),
                torch.empty(2, dtype=torch.int32, device=device),
            )
        if device not in self.grids:
            self.grids[device] = self.extension.decode_grid_size(x)
        output = torch.empty_like(x)
        self.extension.moe_decode(
            x, indices, weights,
            expert.gate_up_proj.view(torch.uint8), expert.gate_up_scale,
            expert.down_proj.view(torch.uint8), expert.down_scale,
            output, *self.workspaces[key], self.grids[device], expert.limit,
        )
        self.calls += 1
        self.layers.add(id(expert))
        return output.to(hidden_states.dtype)

    @contextmanager
    def enabled(self):
        original = DeepseekV4Experts.forward

        def forward(expert, hidden_states, top_k_index, top_k_weights):
            if hidden_states.shape[0] == 1:
                return self(expert, hidden_states, top_k_index, top_k_weights)
            return original(expert, hidden_states, top_k_index, top_k_weights)

        DeepseekV4Experts.forward = forward
        try:
            yield
        finally:
            DeepseekV4Experts.forward = original
