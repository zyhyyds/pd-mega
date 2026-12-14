"""阶段 1：把分阶段 MoE HIP kernel 接入 megakernel.py 的 KernelHooks。

用法：
    from src.kernel_hooks import MoEGPUEngine, build_hooks
    engine = MoEGPUEngine(mod, X, eidx, topk_w, W12, Wout, E=256, I=1280, K=4)
    hooks = build_hooks(engine)
    mk = Megakernel(MegakernelConfig(), hooks)
    mk.launch(RouteMeta(...))
    print(engine.last)   # {"dispatch_ms":..., "gemm1_ms":..., "gemm2_ms":..., "combine_ms":...}
"""

import time

import torch

from .megakernel import KernelHooks


class MoEGPUEngine:
    """持有 GPU tensors 与 workspace，提供与 KernelHooks 签名兼容的分阶段方法。

    route 参数（RouteMeta）保留接口兼容但被忽略——真实路由由 GPU tensor 决定。
    每阶段计时写入 self.last。
    """

    def __init__(self, mod, X, eidx, topk_w, W12, Wout, E: int, I: int, K: int):
        self.mod = mod
        self.X, self.eidx = X, eidx
        self.topk_w = topk_w
        self.W12, self.Wout = W12, Wout
        self.E, self.I, self.K = E, I, K
        self.T, self.H = X.shape
        self.out = torch.zeros(self.T, self.H, dtype=torch.bfloat16, device=X.device)
        self.ws = mod.make_workspace(E, self.T * K, self.H, I, X)
        self.last = {"dispatch_ms": 0.0, "gemm1_ms": 0.0, "gemm2_ms": 0.0, "combine_ms": 0.0}

    def _timed(self, name, fn):
        torch.cuda.synchronize()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        self.last[name] = (time.time() - t0) * 1000

    def dispatch(self, route=None):
        self._timed("dispatch_ms",
                    lambda: self.mod.moe_dispatch(self.X, self.eidx, self.topk_w, self.E, self.ws))

    def gemm1(self, route=None):
        self._timed("gemm1_ms",
                    lambda: self.mod.moe_gemm1(self.X, self.W12, self.E, self.I, self.K, self.ws))

    def swiglu(self, route=None):
        pass  # SwiGLU 已融合进 GEMM1 kernel（gemm1_swiglu_kernel）

    def gemm2(self, route=None):
        self._timed("gemm2_ms",
                    lambda: self.mod.moe_gemm2(self.Wout, self.E, self.H, self.I, self.T, self.K, self.ws))

    def combine(self, route=None):
        self._timed("combine_ms",
                    lambda: self.mod.moe_combine(self.topk_w, self.T, self.H, self.K,
                                                 self.E, self.ws, self.out))

    def result(self) -> torch.Tensor:
        return self.out


def build_hooks(engine: MoEGPUEngine) -> KernelHooks:
    return KernelHooks(
        dispatch=engine.dispatch,
        gemm1=engine.gemm1,
        swiglu=engine.swiglu,
        gemm2=engine.gemm2,
        combine=engine.combine,
        signal_set=None,   # 阶段 2 设备端化
        signal_wait=None,
    )
