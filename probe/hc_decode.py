"""gfx936 fused Hyper-Connection (mHC) decode for DeepSeek-V4 (T=1).

Replaces DeepseekV4HyperConnection.forward, the decoder-layer residual mixing,
and the single-row RMSNorm on decode with HIP kernels. Prefill and unsupported
shapes fall back to the original transformers implementation.
"""

from contextlib import contextmanager

import torch

from hip_extension import load_extension


class HyperConnectionDecode:
    def __init__(self):
        self.extension = load_extension("pd_v4_hc_decode", "bindings_hc.hip", "hc_decode.hip")
        self.calls = 0
        self.layers = set()

    def _decode_forward(self, module, hidden_streams):
        if (
            not hidden_streams.is_cuda
            or hidden_streams.dtype != torch.bfloat16
            or hidden_streams.dim() != 4
            or tuple(hidden_streams.shape) != (1, 1, 4, 4096)
            or getattr(module, "hc_mult", None) != 4
        ):
            return None
        if not hidden_streams.is_contiguous():
            hidden_streams = hidden_streams.contiguous()
        cached = getattr(module, "_hc_fused_f32", None)
        if cached is None:
            fn = module.fn.detach().float().contiguous()
            base = module.base.detach().float().contiguous()
            scale = module.scale.detach().float().contiguous()
            norm_eps = float(module.input_norm.eps)
            hc_eps = float(module.hc_eps)
            iterations = int(module.hc_sinkhorn_iters)
            cached = (fn, base, scale, norm_eps, hc_eps, iterations)
            module._hc_fused_f32 = cached
        fn, base, scale, norm_eps, hc_eps, iterations = cached
        device = hidden_streams.device
        buffers = module.__dict__.get("_fused_hc_bufs")
        if buffers is None or buffers[0].device != device:
            buffers = (
                torch.empty(24, dtype=torch.float32, device=device),
                torch.empty((1, 1, 4), dtype=torch.float32, device=device),
                torch.empty((1, 1, 4, 4), dtype=torch.float32, device=device),
                torch.empty((1, 1, 4096), dtype=torch.bfloat16, device=device),
            )
            module._fused_hc_bufs = buffers
        post, comb, collapsed = self.extension.hyper_connection_decode(
            hidden_streams, fn, base, scale, norm_eps, hc_eps, iterations, *buffers
        )
        self.calls += 1
        self.layers.add(id(module))
        return post, comb, collapsed

    def _decode_norm_forward(self, module, hidden_streams, norm_module):
        if (
            not hidden_streams.is_cuda
            or hidden_streams.dtype != torch.bfloat16
            or hidden_streams.dim() != 4
            or tuple(hidden_streams.shape) != (1, 1, 4, 4096)
            or getattr(module, "hc_mult", None) != 4
        ):
            return None
        weight = getattr(norm_module, "weight", None)
        eps = getattr(norm_module, "variance_epsilon", None)
        if (
            weight is None
            or eps is None
            or not weight.is_cuda
            or weight.device != hidden_streams.device
            or not weight.is_contiguous()
            or weight.numel() != 4096
            or weight.dtype not in (torch.float32, torch.bfloat16)
        ):
            return None
        if not hidden_streams.is_contiguous():
            hidden_streams = hidden_streams.contiguous()
        cached = getattr(module, "_hc_fused_f32", None)
        if cached is None:
            fn = module.fn.detach().float().contiguous()
            base = module.base.detach().float().contiguous()
            scale = module.scale.detach().float().contiguous()
            norm_eps = float(module.input_norm.eps)
            hc_eps = float(module.hc_eps)
            iterations = int(module.hc_sinkhorn_iters)
            cached = (fn, base, scale, norm_eps, hc_eps, iterations)
            module._hc_fused_f32 = cached
        fn, base, scale, norm_eps, hc_eps, iterations = cached
        device = hidden_streams.device
        buffers = module.__dict__.get("_fused_hc_norm_bufs")
        if buffers is None or buffers[0].device != device:
            buffers = (
                torch.empty(24, dtype=torch.float32, device=device),
                torch.empty((1, 1, 4), dtype=torch.float32, device=device),
                torch.empty((1, 1, 4, 4), dtype=torch.float32, device=device),
                torch.empty((1, 1, 4096), dtype=torch.bfloat16, device=device),
            )
            module._fused_hc_norm_bufs = buffers
        post, comb, normed = self.extension.hyper_connection_decode_norm(
            hidden_streams, fn, base, scale, weight, norm_eps,
            float(eps), hc_eps, iterations, *buffers
        )
        self.calls += 1
        self.layers.add(id(module))
        return post, comb, normed

    def _mix(self, hidden_streams, branch, post, comb, out=None):
        if not branch.is_contiguous():
            branch = branch.contiguous()
        if out is None:
            return self.extension.hyper_connection_mix(hidden_streams, branch, post, comb)
        return self.extension.hyper_connection_mix(
            hidden_streams, branch, post, comb, out
        )

    @staticmethod
    def _rmsnorm_ready(module, x):
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.dim() >= 1
            and x.numel() == x.shape[-1]
            and 0 < x.shape[-1] <= 8192
            and module.weight.is_cuda
            and module.weight.dtype in (torch.float32, torch.bfloat16)
            and module.weight.is_contiguous()
            and module.weight.numel() == x.shape[-1]
        )

    @contextmanager
    def enabled(self):
        import transformers.models.deepseek_v4.modeling_deepseek_v4 as modeling

        hc_cls = modeling.DeepseekV4HyperConnection
        layer_cls = modeling.DeepseekV4DecoderLayer
        norm_cls = modeling.DeepseekV4RMSNorm
        original_hc = hc_cls.forward
        original_layer = layer_cls.forward
        original_norm = norm_cls.forward

        def fused_hc_forward(module, hidden_streams):
            result = self._decode_forward(module, hidden_streams)
            if result is not None:
                return result
            return original_hc(module, hidden_streams)

        def fused_layer_forward(layer, hidden_states, input_ids=None, **kwargs):
            if (
                not hidden_states.is_cuda
                or hidden_states.dtype != torch.bfloat16
                or hidden_states.dim() != 4
                or tuple(hidden_states.shape) != (1, 1, 4, 4096)
            ):
                return original_layer(layer, hidden_states, input_ids=input_ids, **kwargs)
            device = hidden_states.device
            mix_bufs = layer.__dict__.get("_fused_mix_bufs")
            if mix_bufs is None or mix_bufs[0].device != device:
                mix_bufs = (
                    torch.empty((1, 1, 4, 4096), dtype=torch.bfloat16, device=device),
                    torch.empty((1, 1, 4, 4096), dtype=torch.bfloat16, device=device),
                )
                layer._fused_mix_bufs = mix_bufs
            post, comb, attn_in = None, None, None
            fused = self._decode_norm_forward(
                layer.attn_hc, hidden_states, layer.input_layernorm
            )
            if fused is not None:
                post, comb, attn_in = fused
            else:
                post, comb, collapsed = layer.attn_hc(hidden_states)
                attn_in = layer.input_layernorm(collapsed)
            attn_output, _ = layer.self_attn(attn_in, **kwargs)
            hidden_states = self._mix(
                hidden_states, attn_output, post, comb, mix_bufs[0]
            )
            fused = self._decode_norm_forward(
                layer.ffn_hc, hidden_states, layer.post_attention_layernorm
            )
            if fused is not None:
                post, comb, mlp_in = fused
            else:
                post, comb, collapsed = layer.ffn_hc(hidden_states)
                mlp_in = layer.post_attention_layernorm(collapsed)
            mlp_output = layer.mlp(mlp_in, input_ids=input_ids)
            return self._mix(hidden_states, mlp_output, post, comb, mix_bufs[1])

        def fused_norm_forward(module, x):
            if self._rmsnorm_ready(module, x):
                out = module.__dict__.get("_fused_norm_out")
                if (
                    out is None
                    or out.device != x.device
                    or out.dtype != x.dtype
                    or out.shape != x.shape
                ):
                    out = torch.empty_like(x)
                    module._fused_norm_out = out
                return self.extension.rmsnorm_bf16(
                    x, module.weight, float(module.variance_epsilon), out
                )
            return original_norm(module, x)

        hc_cls.forward = fused_hc_forward
        layer_cls.forward = fused_layer_forward
        norm_cls.forward = fused_norm_forward
        try:
            yield
        finally:
            hc_cls.forward = original_hc
            layer_cls.forward = original_layer
            norm_cls.forward = original_norm
