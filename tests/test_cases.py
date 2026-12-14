"""三级测试用例生成器：L0 算子级 / L1 缩小配置 / L2 全模型。"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TestCase:
    case_id: str
    level: str          # "L0" | "L1" | "L2"
    model: str          # "A_mla" | "B_gqa"
    tokens: int
    hidden: int
    inter: int
    experts: int
    top_k: int
    quant: str
    distribution: str   # "uniform" | "skew" | "extreme_skew"
    note: str = ""


def l0_cases() -> List[TestCase]:
    """算子级：覆盖两模型形状与量化路径。"""
    cases = []
    # 模型 A（MLA / FP8 / 256 experts / H=7168）
    for i, (t, dist) in enumerate(
        [(256, "uniform"), (512, "uniform"), (2048, "uniform"), (8192, "skew"), (256, "extreme_skew")], 1
    ):
        cases.append(TestCase(f"A_l0_{i:02d}", "L0", "A_mla", t, 7168, 2048, 256, 8, "fp8", dist))
    # 模型 B（GQA / INT8 / 160 experts / H=5120）
    for i, (t, dist) in enumerate(
        [(256, "uniform"), (512, "uniform"), (2048, "uniform"), (8192, "skew"), (256, "extreme_skew")], 1
    ):
        cases.append(TestCase(f"B_l0_{i:02d}", "L0", "B_gqa", t, 5120, 1536, 160, 8, "int8", dist))
    return cases


def l1_cases() -> List[TestCase]:
    """缩小配置：decode B=1/2/4/8 是 megakernel 闸门主战场。"""
    cases = []
    for model, h, inter, experts, quant in [
        ("A_mla", 7168, 2048, 256, "fp8"),
        ("B_gqa", 5120, 1536, 160, "int8"),
    ]:
        for b in (1, 2, 4, 8):
            cases.append(
                TestCase(f"{model}_l1_b{b}", "L1", model, b, h, inter, experts, 8, quant, "uniform",
                         note="decode gate")
            )
    return cases


def l2_cases() -> List[TestCase]:
    """全模型：服务级 goodput / TTFT / ITL。"""
    cases = []
    for model, h, inter, experts, quant in [
        ("A_mla", 7168, 2048, 256, "fp8"),
        ("B_gqa", 5120, 1536, 160, "int8"),
    ]:
        for conc in (1, 4, 16):
            cases.append(
                TestCase(f"{model}_l2_c{conc}", "L2", model, conc, h, inter, experts, 8, quant, "uniform",
                         note=f"concurrency={conc}")
            )
    return cases


def all_cases() -> List[TestCase]:
    return l0_cases() + l1_cases() + l2_cases()


def coverage_matrix() -> Dict[str, List[str]]:
    """覆盖维度报告。"""
    cases = all_cases()
    return {
        "levels": sorted({c.level for c in cases}),
        "models": sorted({c.model for c in cases}),
        "quants": sorted({c.quant for c in cases}),
        "distributions": sorted({c.distribution for c in cases}),
        "hidden_sizes": sorted({str(c.hidden) for c in cases}),
        "expert_counts": sorted({str(c.experts) for c in cases}),
        "total": [str(len(cases))],
    }
