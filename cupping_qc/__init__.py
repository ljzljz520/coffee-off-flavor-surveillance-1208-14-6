"""杯测异味回放与批次比例区间检查工具。"""
from .records import CONFIRMED_DEFECTS, TESTSET_SIZE, CupRecord, CuppingLog, generate_test_set
from .stats import BatchStat, batch_stat, wilson_interval
from .validation import (
    COVERAGE_BATCHES,
    COVERAGE_MAX,
    COVERAGE_MIN,
    PERF_BUDGET_SECONDS,
    SHUFFLE_ROUNDS,
    SHUFFLE_WORKERS,
    simulate_coverage,
    stress_shuffle_throughput,
    verify_defects_survive_shuffle,
)

__all__ = [
    "CONFIRMED_DEFECTS",
    "TESTSET_SIZE",
    "CupRecord",
    "CuppingLog",
    "generate_test_set",
    "BatchStat",
    "batch_stat",
    "wilson_interval",
    "simulate_coverage",
    "stress_shuffle_throughput",
    "verify_defects_survive_shuffle",
    "COVERAGE_BATCHES",
    "COVERAGE_MIN",
    "COVERAGE_MAX",
    "SHUFFLE_ROUNDS",
    "SHUFFLE_WORKERS",
    "PERF_BUDGET_SECONDS",
]
