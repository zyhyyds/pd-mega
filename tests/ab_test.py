"""A/B 测试框架：同卡交替、≥5 样本、显著性判断、CSV 输出。"""

import csv
import statistics
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class ABResult:
    samples_a: List[float]
    samples_b: List[float]
    mean_a: float
    mean_b: float
    gain: float
    significant: bool
    threshold: float


def run_ab(
    run_a: Callable[[], float],
    run_b: Callable[[], float],
    rounds: int = 5,
    warmup: int = 1,
    quality: str = "lower",
    threshold: float = 0.05,
) -> ABResult:
    """同卡交替 A/B。run_a/run_b 各返回一个指标数值。"""
    for _ in range(warmup):
        run_a(); run_b()

    a: List[float] = []
    b: List[float] = []
    for i in range(rounds):
        if i % 2 == 0:
            a.append(run_a()); b.append(run_b())
        else:
            b.append(run_b()); a.append(run_a())

    mean_a = statistics.mean(a)
    mean_b = statistics.mean(b)
    if quality == "lower":
        gain = (mean_a - mean_b) / mean_a if mean_a else 0.0
    else:
        gain = (mean_b - mean_a) / mean_a if mean_a else 0.0
    return ABResult(a, b, mean_a, mean_b, gain, gain >= threshold, threshold)


def to_csv(path: str, result: ABResult) -> None:
    """输出 CSV。"""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "side", "metric"])
        for i, v in enumerate(result.samples_a, 1):
            w.writerow([i, "A", v])
        for i, v in enumerate(result.samples_b, 1):
            w.writerow([i, "B", v])


def compare_models(
    res_a: ABResult,
    res_b: ABResult,
    threshold: float = 0.05,
) -> Dict[str, str]:
    """跨模型泛化判定。"""
    ok_a = res_a.gain >= threshold
    ok_b = res_b.gain >= threshold
    if ok_a and ok_b:
        return {"verdict": "generalizable", "detail": "两模型同向且均达标"}
    if ok_a or ok_b:
        return {"verdict": "model_specific", "detail": "仅单模型达标"}
    return {"verdict": "not_effective", "detail": "两模型均未达标"}
