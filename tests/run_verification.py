#!/usr/bin/env python3
"""验证框架入口。

--dry-run 模式不依赖硬件，验证框架结构与接口完整性。
真实模式需接入推理服务与各阶段 hook。
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import InferenceServer, Request, SystemConfig
from tests.ab_test import ABResult, compare_models, run_ab
from tests.correctness import (
    check_fail_ratio,
    check_resource_constraints,
    check_rounding_points,
)
from tests.test_cases import all_cases, coverage_matrix


def dry_run() -> Dict[str, object]:
    """结构验证：不依赖硬件。"""
    cases = all_cases()
    srv = InferenceServer(SystemConfig())
    req = Request("dry_1", prompt_len=128, max_new_tokens=3)
    results = srv.run_request(req)

    # 正确性框架自检
    corr = check_fail_ratio("dry", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    res_errs = check_resource_constraints(0, 200, 32768, 64, 2)
    rounding_errs = check_rounding_points({"R1": True, "R2": True, "R3": True})

    # A/B 框架自检（模拟指标）
    ab = run_ab(lambda: 100.0, lambda: 90.0, rounds=5, warmup=1)
    cross = compare_models(ab, ab)

    return {
        "cases_total": len(cases),
        "coverage": coverage_matrix(),
        "server_steps": len(results),
        "server_launches": sum(r.n_launches for r in results),
        "correctness_pass": corr.passed,
        "resource_violations": res_errs,
        "rounding_violations": rounding_errs,
        "ab_gain": round(ab.gain, 4),
        "ab_significant": ab.significant,
        "cross_model_verdict": cross["verdict"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="v3 验证框架")
    ap.add_argument("--dry-run", action="store_true", help="不依赖硬件的结构验证")
    ap.add_argument("--out", default=str(ROOT / "results" / "dry_run.json"))
    args = ap.parse_args()

    if not args.dry_run:
        print("真实模式需接入推理服务；当前仅提供 --dry-run。")
        return

    out = dry_run()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
