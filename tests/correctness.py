"""正确性门禁：fail_ratio、舍入点、资源约束。"""

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class CorrectnessResult:
    case_id: str
    fail_ratio: float
    rtol: float
    passed: bool
    reasons: List[str]


def check_fail_ratio(
    case_id: str,
    ref: Sequence[float],
    cand: Sequence[float],
    rtol: float = 1e-3,
    max_fail: float = 0.01,
) -> CorrectnessResult:
    """逐元素相对误差检查。"""
    if len(ref) != len(cand):
        return CorrectnessResult(case_id, 1.0, rtol, False, ["长度不一致"])
    fails = 0
    for a, b in zip(ref, cand):
        denom = max(abs(a), 1e-12)
        if abs(a - b) / denom > rtol:
            fails += 1
    ratio = fails / len(ref)
    reasons = []
    if ratio >= max_fail:
        reasons.append(f"fail_ratio={ratio:.4f} >= {max_fail}")
    return CorrectnessResult(case_id, ratio, rtol, not reasons, reasons)


def check_resource_constraints(
    scratch_bytes: int,
    vgpr: int,
    lds_bytes: int,
    tile_k_bytes: int,
    n_wave_per_simd: int,
    has_agpr: bool = False,
) -> List[str]:
    """返回违反的硬约束。"""
    errs = []
    if scratch_bytes != 0:
        errs.append(f"scratch={scratch_bytes} != 0")
    if vgpr > 256:
        errs.append(f"VGPR={vgpr} > 256")
    if lds_bytes > 65536:
        errs.append(f"LDS={lds_bytes} > 65536")
    if tile_k_bytes % 64 != 0:
        errs.append(f"tile_k_bytes={tile_k_bytes} % 64 != 0")
    if n_wave_per_simd < 2:
        errs.append(f"wave_per_simd={n_wave_per_simd} < 2")
    if has_agpr:
        errs.append("AGPR 不允许")
    return errs


def check_rounding_points(rounding_log: Dict[str, bool]) -> List[str]:
    """bf16 三个舍入点 R1/R2/R3 必须全部复刻。"""
    errs = []
    for k in ("R1", "R2", "R3"):
        if not rounding_log.get(k, False):
            errs.append(f"舍入点 {k} 未复刻")
    return errs
