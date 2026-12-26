"""Load and select the gfx936 single-token INT8-W8A8 MoE kernel."""

from contextlib import contextmanager

import torch
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Experts,
    DeepseekV4MLP,
    DeepseekV4TopKRouter,
)

from hip_extension import load_extension


class MegakernelDecode:
    def __init__(self):
        self.extension = load_extension(
            "pd_moe_megakernel", "bindings_mega.hip", "moe_megakernel.hip", "bf16_gemv.hip"
        )
        self.workspaces = {}
        self.grids = {}
        self.calls = 0
        self.layers = set()
        self.shared_calls = 0
        self.shared_layers = set()
        self.shared_consts = {}
        self.shared_workspaces = {}
        self.routed_outputs = {}
        self.shared_outputs = {}

    def _launch(self, x, indices, weights, gate_up, gate_up_scale, down, down_scale, limit, output):
        device = x.device
        routes = indices.numel()
        intermediate = down.size(2)
        hidden = x.size(1)
        stream = torch.cuda.current_stream(device).cuda_stream
        key = (device, stream, routes, intermediate, hidden)
        if key not in self.workspaces:
            self.workspaces[key] = (
                torch.empty((routes, intermediate), dtype=torch.float32, device=device),
                torch.empty((routes, hidden), dtype=torch.float32, device=device),
                torch.empty(hidden, dtype=torch.int8, device=device),
                torch.empty((routes, intermediate), dtype=torch.int8, device=device),
                torch.empty(1 + routes, dtype=torch.float32, device=device),
                torch.empty(2, dtype=torch.int32, device=device),
            )
        if device not in self.grids:
            self.grids[device] = self.extension.decode_grid_size(x)
        self.extension.moe_decode(
            x, indices, weights, gate_up, gate_up_scale, down, down_scale,
            output, *self.workspaces[key], self.grids[device], limit,
        )
        return output

    def __call__(self, expert, hidden_states, top_k_index, top_k_weights):
        if hidden_states.dtype != torch.bfloat16:
            x = hidden_states.to(torch.bfloat16)
        else:
            x = hidden_states
        if not x.is_contiguous():
            x = x.contiguous()
        if top_k_index.dtype != torch.int32:
            indices = top_k_index.to(torch.int32)
        else:
            indices = top_k_index
        if not indices.is_contiguous():
            indices = indices.contiguous()
        if top_k_weights.dtype != torch.float32:
            weights = top_k_weights.to(torch.float32)
        else:
            weights = top_k_weights
        if not weights.is_contiguous():
            weights = weights.contiguous()
        device = x.device
        key = (device, x.shape, x.dtype)
        output = self.routed_outputs.get(key)
        if output is None:
            output = torch.empty_like(x)
            self.routed_outputs[key] = output
        self._launch(
            x, indices, weights,
            expert.gate_up_proj, expert.gate_up_scale,
            expert.down_proj, expert.down_scale, expert.limit, output,
        )
        self.calls += 1
        self.layers.add(id(expert))
        if hidden_states.dtype != output.dtype:
            return output.to(hidden_states.dtype)
        return output

    def shared_expert(self, shared, hidden_states):
        if not hasattr(shared, "_int8_gate_up"):
            return None
        if hidden_states.dtype != torch.bfloat16:
            x = hidden_states.to(torch.bfloat16)
        else:
            x = hidden_states
        if not x.is_contiguous():
            x = x.contiguous()
        if x.dim() == 3 and x.size(0) == 1 and x.size(1) == 1:
            x = x.view(1, x.size(-1))
        elif x.dim() != 2 or x.size(0) != 1:
            return None
        if shared._int8_gate_up.device != x.device:
            return None
        if x.device not in self.shared_consts:
            self.shared_consts[x.device] = (
                torch.zeros(1, dtype=torch.int32, device=x.device),
                torch.ones(1, dtype=torch.float32, device=x.device),
            )
        intermediate = shared._int8_down.size(2)
        key = (x.device, intermediate)
        act = self.shared_workspaces.get(key)
        if act is None:
            act = torch.empty(intermediate, dtype=torch.float32, device=x.device)
            self.shared_workspaces[key] = act
        out_key = (x.device, x.shape, x.dtype, hidden_states.shape)
        cached = self.shared_outputs.get(out_key)
        if cached is None:
            output = torch.empty_like(x)
            cached = (output, output.view(hidden_states.shape))
            self.shared_outputs[out_key] = cached
        output, out_view = cached
        self.extension.shared_expert_decode(
            x, shared._int8_gate_up, shared._int8_gate_up_scale,
            shared._int8_down, shared._int8_down_scale, act, output, float(shared.limit),
        )
        self.shared_calls += 1
        self.shared_layers.add(id(shared))
        if hidden_states.dtype != output.dtype:
            return out_view.to(hidden_states.dtype)
        return out_view

    @contextmanager
    def enabled(self):
        original_experts = DeepseekV4Experts.forward
        original_mlp = DeepseekV4MLP.forward
        original_router = DeepseekV4TopKRouter.forward

        def experts_forward(expert, hidden_states, top_k_index, top_k_weights):
            if hidden_states.shape[0] == 1:
                return self(expert, hidden_states, top_k_index, top_k_weights)
            return original_experts(expert, hidden_states, top_k_index, top_k_weights)

        def shared_forward(mlp, x):
            if (
                not mlp.training
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.dim() >= 1
                and x.numel() == x.shape[-1]
                and hasattr(mlp, "_int8_gate_up")
                and mlp._int8_gate_up.shape[-1] == x.shape[-1]
            ):
                result = self.shared_expert(mlp, x)
                if result is not None:
                    return result
            return original_mlp(mlp, x)

        def router_forward(router, hidden_states):
            if (
                hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.numel() == router.hidden_dim
                and router.weight.dtype == torch.bfloat16
                and router.weight.shape == (router.num_experts, router.hidden_dim)
                and router.e_score_correction_bias.dtype in (torch.float32, torch.bfloat16)
                and router.e_score_correction_bias.is_contiguous()
                and router.num_experts <= 256
                and router.top_k <= 16
            ):
                if not hidden_states.is_contiguous():
                    hidden_input = hidden_states.contiguous()
                else:
                    hidden_input = hidden_states
                device = hidden_states.device
                bufs = router.__dict__.get("_fused_router_bufs")
                if (
                    bufs is None
                    or bufs[0].device != device
                    or bufs[0].shape[1] != router.num_experts
                    or bufs[1].shape[1] != router.top_k
                ):
                    bufs = (
                        torch.empty((1, router.num_experts), dtype=torch.bfloat16, device=device),
                        torch.empty((1, router.top_k), dtype=torch.float32, device=device),
                        torch.empty((1, router.top_k), dtype=torch.int32, device=device),
                    )
                    router._fused_router_bufs = bufs
                logits = self.extension.router_gemv(router.weight, hidden_input, bufs[0])
                weights, indices = self.extension.router_post(
                    logits, router.e_score_correction_bias,
                    int(router.top_k), float(router.routed_scaling_factor),
                    bufs[1], bufs[2],
                )
                return logits, weights, indices
            return original_router(router, hidden_states)

        DeepseekV4Experts.forward = experts_forward
        DeepseekV4MLP.forward = shared_forward
        DeepseekV4TopKRouter.forward = router_forward
        try:
            yield
        finally:
            DeepseekV4Experts.forward = original_experts
            DeepseekV4MLP.forward = original_mlp
            DeepseekV4TopKRouter.forward = original_router
