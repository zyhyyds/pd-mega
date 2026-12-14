"""Megakernel 骨架：单 kernel 内 phase/signal 表达依赖。

这里给出接口与伪代码，不含硬件相关 intrinsic。
真实实现需按目标硬件填充 signal/fence 与 LDS 双缓冲。
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .types import PhaseSignal, RouteMeta


@dataclass
class MegakernelConfig:
    """硬件相关参数，需实测填充。"""
    n_wave_per_simd: int = 2
    lds_bytes: int = 65536
    vgpr_max: int = 256
    scratch_allowed: int = 0
    tile_k_bytes: int = 64
    comm_cu_ratio: float = 0.20
    chunk_count: int = 4


@dataclass
class KernelHooks:
    """硬件相关 hook，由部署方注入。"""
    dispatch: Optional[Callable] = None
    gemm1: Optional[Callable] = None
    swiglu: Optional[Callable] = None
    gemm2: Optional[Callable] = None
    combine: Optional[Callable] = None
    signal_set: Optional[Callable] = None
    signal_wait: Optional[Callable] = None


class Megakernel:
    """D 端常驻 kernel 骨架。

    目标：一个 step 一次 launch，内部用 phase 位掩码交接依赖。
    """

    def __init__(self, cfg: MegakernelConfig, hooks: KernelHooks) -> None:
        self.cfg = cfg
        self.hooks = hooks
        self._launches = 0

    def launch(self, route: RouteMeta) -> Dict[str, float]:
        """执行一次 decode step 的调度骨架。

        骨架阶段所有 hook 默认为 None，不会执行任何 kernel；
        返回的耗时恒为 0.0，表示"未测量"，而非 kernel 耗时为零。
        """
        has_kernel = any(v is not None for v in vars(self.hooks).values())
        if has_kernel:
            self._launches += 1
        sig = PhaseSignal()

        # phase 0: dispatch / recv
        if self.hooks.dispatch:
            self.hooks.dispatch(route)
        sig.set(PhaseSignal.RECV_DONE)
        self._wait(sig, PhaseSignal.RECV_DONE)

        # phase 1: GEMM1 + SwiGLU（epilogue 融合）
        if self.hooks.gemm1:
            self.hooks.gemm1(route)
        if self.hooks.swiglu:
            self.hooks.swiglu(route)
        sig.set(PhaseSignal.GEMM1_DONE)
        self._wait(sig, PhaseSignal.GEMM1_DONE)

        # phase 2: quant + GEMM2
        if self.hooks.gemm2:
            self.hooks.gemm2(route)
        sig.set(PhaseSignal.GEMM2_DONE)

        # phase 3: combine
        if self.hooks.combine:
            self.hooks.combine(route)
        sig.set(PhaseSignal.COMBINE_DONE)

        return {
            "dispatch_ms": 0.0,   # 未测量（hook 为空或未提供计时回调）
            "gemm1_ms": 0.0,
            "gemm2_ms": 0.0,
            "combine_ms": 0.0,
            "n_launches": float(1 if has_kernel else 0),
        }

    def _wait(self, sig: PhaseSignal, bit: int) -> None:
        if self.hooks.signal_wait:
            self.hooks.signal_wait(sig, bit)
        else:
            sig.wait(bit)

    def check_constraints(self) -> List[str]:
        """返回违反的硬约束列表。"""
        errs: List[str] = []
        if self.cfg.n_wave_per_simd < 2:
            errs.append("每 SIMD wave 数 < 2")
        if self.cfg.lds_bytes > 65536:
            errs.append("LDS 超过 64 KB")
        if self.cfg.vgpr_max > 256:
            errs.append("VGPR 超过 256")
        if self.cfg.scratch_allowed != 0:
            errs.append("scratch != 0")
        if self.cfg.tile_k_bytes % 64 != 0:
            errs.append("tile_k_bytes 不是 64 的倍数")
        return errs

    @property
    def n_launches(self) -> int:
        return self._launches
