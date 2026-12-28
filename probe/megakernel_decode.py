"""Load and select the gfx936 single-token INT8-W8A8 MoE kernel."""

from contextlib import contextmanager

import torch
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Experts,
    DeepseekV4MLP,
    DeepseekV4SparseMoeBlock,
    DeepseekV4TopKRouter,
)

from hip_extension import load_extension


class MegakernelDecode:
    def __init__(self):
        self.extension = load_extension(
            "pd_moe_megakernel", "bindings_mega.hip", "moe_megakernel.hip", "bf16_gemv.hip"
        )
        self.workspaces = {}
        self.barrier_phases = {}
        self.grids = {}
        self.calls = 0
        self.layers = set()
        self.shared_calls = 0
        self.shared_layers = set()
        self.shared_consts = {}
        self.shared_workspaces = {}
        self.routed_outputs = {}
        self.routed_views = {}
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
                torch.zeros(2, dtype=torch.int32, device=device),
            )
            self.barrier_phases[key] = 0
        if device not in self.grids:
            self.grids[device] = self.extension.decode_grid_size(x)
        phase = self.barrier_phases[key]
        self.barrier_phases[key] = (phase + 4) & 0x3fffffff
        self.extension.moe_decode(
            x, indices, weights, gate_up, gate_up_scale, down, down_scale,
            output, *self.workspaces[key], self.grids[device], limit, phase,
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

    def moe_block(self, block, hidden_states, input_ids=None):
        if getattr(block, "is_hash", False):
            return None
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.dim() != 3
            or hidden_states.shape[0] != 1
            or hidden_states.shape[1] != 1
        ):
            return None
        device = hidden_states.device
        hidden = hidden_states.shape[2]
        state = block.__dict__.get("_fused_moe_block_state")
        if state is None or state[0] != device or state[1] != hidden:
            gate = getattr(block, "gate", None)
            expert = getattr(block, "experts", None)
            shared = getattr(block, "shared_experts", None)
            if (
                gate is None or expert is None or shared is None
                or not hasattr(gate, "weight")
                or not hasattr(gate, "e_score_correction_bias")
                or not hasattr(gate, "top_k")
                or not hasattr(gate, "routed_scaling_factor")
                or not hasattr(expert, "gate_up_proj")
                or not hasattr(expert, "gate_up_scale")
                or not hasattr(expert, "down_proj")
                or not hasattr(expert, "down_scale")
                or not hasattr(expert, "limit")
                or not hasattr(shared, "_int8_gate_up")
                or not hasattr(shared, "_int8_down")
                or not hasattr(shared, "_int8_gate_up_scale")
                or not hasattr(shared, "_int8_down_scale")
                or not hasattr(shared, "limit")
            ):
                return None
            rw = gate.weight
            bias = gate.e_score_correction_bias
            top_k = int(gate.top_k)
            num_experts = int(getattr(gate, "num_experts", rw.shape[0]))
            if (
                not rw.is_cuda or rw.device != device
                or rw.dtype != torch.bfloat16 or not rw.is_contiguous()
                or rw.dim() != 2 or rw.shape[1] != hidden
                or rw.shape[0] != num_experts or num_experts > 256 or top_k > 16
                or not bias.is_cuda or bias.device != device or not bias.is_contiguous()
                or bias.dtype not in (torch.float32, torch.bfloat16)
                or bias.numel() != num_experts
                or not expert.gate_up_proj.is_cuda or expert.gate_up_proj.device != device
                or not expert.down_proj.is_cuda or expert.down_proj.device != device
                or not shared._int8_gate_up.is_cuda or shared._int8_gate_up.device != device
                or not shared._int8_down.is_cuda or shared._int8_down.device != device
            ):
                return None
            shared_inter = int(shared._int8_down.size(2))
            logits = torch.empty((1, num_experts), dtype=torch.bfloat16, device=device)
            weights = torch.empty((1, top_k), dtype=torch.float32, device=device)
            indices = torch.empty((1, top_k), dtype=torch.int32, device=device)
            act = torch.empty(shared_inter, dtype=torch.float32, device=device)
            state = (
                device, hidden, rw, bias, top_k, float(gate.routed_scaling_factor),
                logits, weights, indices, expert, shared, shared_inter, act,
            )
            block._fused_moe_block_state = state
        (
            device, hidden, rw, bias, top_k, scaling,
            logits, weights, indices, expert, shared, shared_inter, act,
        ) = state
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        flat = hidden_states.view(1, hidden)
        self.extension.router_gemv(rw, flat, logits)
        self.extension.router_post(logits, bias, top_k, scaling, weights, indices)
        key = (device, flat.shape, flat.dtype)
        output = self.routed_outputs.get(key)
        if output is None:
            output = torch.empty((1, hidden), dtype=torch.bfloat16, device=device)
            self.routed_outputs[key] = output
            self.routed_views[key] = output.view(1, 1, hidden)
        elif key not in self.routed_views:
            self.routed_views[key] = output.view(1, 1, hidden)
        self._launch(
            flat, indices, weights,
            expert.gate_up_proj, expert.gate_up_scale,
            expert.down_proj, expert.down_scale, expert.limit, output,
        )
        self.calls += 1
        self.layers.add(id(expert))
        self.extension.shared_expert_decode(
            flat, shared._int8_gate_up, shared._int8_gate_up_scale,
            shared._int8_down, shared._int8_down_scale, act, output,
            float(shared.limit), output,
        )
        self.shared_calls += 1
        self.shared_layers.add(id(shared))
        return self.routed_views[key]

    @contextmanager
    def enabled(self):
        original_experts = DeepseekV4Experts.forward
        original_mlp = DeepseekV4MLP.forward
        original_router = DeepseekV4TopKRouter.forward
        original_sparse = DeepseekV4SparseMoeBlock.forward

        def sparse_forward(block, hidden_states, input_ids=None):
            result = self.moe_block(block, hidden_states, input_ids)
            if result is not None:
                return result
            return original_sparse(block, hidden_states, input_ids=input_ids)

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
        DeepseekV4SparseMoeBlock.forward = sparse_forward
        try:
            yield
        finally:
            DeepseekV4Experts.forward = original_experts
            DeepseekV4MLP.forward = original_mlp
            DeepseekV4TopKRouter.forward = original_router
            DeepseekV4SparseMoeBlock.forward = original_sparse
