"""命令行入口：python -m cupping_qc [serve|validate]"""
from __future__ import annotations

import argparse
import json

from .validation import (
    COVERAGE_MAX,
    COVERAGE_MIN,
    SHUFFLE_ROUNDS,
    simulate_coverage,
    stress_shuffle_throughput,
    verify_defects_survive_shuffle,
)
from .webapp import serve


def run_validation(true_rate: float) -> int:
    print(f"[1/3] 固定种子重放 200 批低频盲样（真实发生率 {true_rate:.3%}），Wilson 95% 区间覆盖率...")
    report = simulate_coverage(true_rate)
    print(f"      覆盖 {report.covered}/{report.n_batches} 批（要求 {COVERAGE_MIN}–{COVERAGE_MAX}）-> "
          f"{'通过' if report.passes else '失败'}")

    print(f"[2/3] {SHUFFLE_ROUNDS} 轮重排后 7 处确认异味溯源校验...")
    surv = verify_defects_survive_shuffle()
    print(f"      异味袋号 {surv['defect_bag_ids']} 全部按原编号追回 -> "
          f"{'通过' if surv['survived'] else '失败'}（串行参考耗时 {surv['elapsed_seconds']:.3f}s）")

    print("[3/3] 四核并行 600 轮重排性能测试（预算 3 秒）...")
    perf = stress_shuffle_throughput()
    print(f"      {perf['rounds']} 轮 / {perf['workers']} 进程，耗时 {perf['elapsed_seconds']:.3f}s，"
          f"排列全部合法 -> {'通过' if perf['within_budget'] and perf['all_valid_permutations'] else '失败'}")

    ok = report.passes and surv["survived"] and perf["within_budget"] and perf["all_valid_permutations"]
    print(json.dumps({"coverage": report.covered, "survive": surv["survived"],
                      "perf_seconds": round(perf["elapsed_seconds"], 3), "pass": ok},
                     ensure_ascii=False))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="杯测检查窗口")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("serve", help="启动网页检查窗口")
    v = sub.add_parser("validate", help="跑覆盖率/溯源/性能验证")
    v.add_argument("--rate", type=float, default=0.007, help="模拟真实异味发生率")
    args = parser.parse_args()
    if args.cmd == "validate":
        return run_validation(args.rate)
    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
