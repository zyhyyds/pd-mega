"""gfx936 fused Hyper-Connection (mHC) decode for DeepSeek-V4 (T=1).

Replaces DeepseekV4HyperConnection.forward on single-token decode with two
small HIP kernels: normalized projection + Sinkhorn/collapse. Prefill and
unsupported shapes fall back to the original transformers implementation.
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
        x = hidden_streams.contiguous()
        fn = module.fn.detach().float().contiguous()
        base = module.base.detach().float().contiguous()
        scale = module.scale.detach().float().contiguous()
        norm_eps = float(module.input_norm.eps)
        hc_eps = float(module.hc_eps)
        iterations = int(module.hc_sinkhorn_iters)
        post, comb, collapsed = self.extension.hyper_connection_decode(
            x, fn, base, scale, norm_eps, hc_eps, iterations
        )
        self.calls += 1
        self.layers.add(id(module))
        return post, comb, collapsed

    @contextmanager
    def enabled(self):
        import transformers.models.deepseek_v4.modeling_deepseek_v4 as modeling

        cls = modeling.DeepseekV4HyperConnection
        original = cls.forward

        def fused_forward(module, hidden_streams):
            result = self._decode_forward(module, hidden_streams)
            if result is not None:
                return result
            return original(module, hidden_streams)

        cls.forward = fused_forward
        try:
            yield
        finally:
            cls.forward = original
