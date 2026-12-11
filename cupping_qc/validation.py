"""固定种子重放验证：区间覆盖率与重排性能/溯源正确性。"""
from __future__ import annotations

import multiprocessing as mp
import random
import time
from dataclasses import dataclass, field

from .records import CONFIRMED_DEFECTS, TESTSET_SIZE, CuppingLog, generate_test_set
from .stats import wilson_interval

COVERAGE_BATCHES = 200
COVERAGE_MIN = 180
COVERAGE_MAX = 198
SHUFFLE_ROUNDS = 600
SHUFFLE_WORKERS = 4
PERF_BUDGET_SECONDS = 3.0
COVERAGE_SEED = 20261211


@dataclass
class CoverageReport:
    true_rate: float
    batch_n: int
    n_batches: int
    covered: int
    passes: bool
    details: list[dict] = field(default_factory=list)


def simulate_coverage(
    true_rate: float,
    batch_n: int = TESTSET_SIZE,
    n_batches: int = COVERAGE_BATCHES,
    seed: int = COVERAGE_SEED,
) -> CoverageReport:
    """用固定种子重放 n_batches 批已知发生率的低频盲样，统计 Wilson 区间命中率。"""
    rng = random.Random(seed)
    details: list[dict] = []
    covered = 0
    for b in range(n_batches):
        k = sum(1 for _ in range(batch_n) if rng.random() < true_rate)
        lo, hi = wilson_interval(k, batch_n)
        hit = lo <= true_rate <= hi
        covered += int(hit)
        details.append({
            "batch_id": f"SIM-{b:04d}",
            "n": batch_n,
            "defects": k,
            "rate": k / batch_n,
            "ci_low": lo,
            "ci_high": hi,
            "true_rate": true_rate,
            "covered": hit,
        })
    return CoverageReport(
        true_rate=true_rate,
        batch_n=batch_n,
        n_batches=n_batches,
        covered=covered,
        passes=COVERAGE_MIN <= covered <= COVERAGE_MAX,
        details=details,
    )


def _shuffle_chunk(args: tuple[int, int, int]) -> tuple[int, bool]:
    """子进程：独立随机流重放若干轮 Fisher-Yates，每轮校验仍是合法排列。"""
    rounds, size, seed = args
    rng = random.Random(seed)
    order = list(range(size))
    full = set(order)
    for _ in range(rounds):
        rng.shuffle(order)
        if len(order) != size or set(order) != full:
            return rounds, False
    return rounds, True


def stress_shuffle_throughput(
    rounds: int = SHUFFLE_ROUNDS,
    size: int = TESTSET_SIZE,
    workers: int = SHUFFLE_WORKERS,
    base_seed: int = COVERAGE_SEED,
) -> dict:
    """四核并行跑满 rounds 轮重排，返回耗时与是否在 3 秒预算内。"""
    workers = max(1, min(workers, rounds))
    chunk = rounds // workers
    sizes = [chunk] * (workers - 1) + [rounds - chunk * (workers - 1)]
    tasks = [(r, size, base_seed + i + 1) for i, r in enumerate(sizes)]

    start = time.perf_counter()
    with mp.Pool(processes=workers) as pool:
        results = pool.map(_shuffle_chunk, tasks)
    elapsed = time.perf_counter() - start

    done = sum(r for r, ok in results)
    return {
        "rounds": done,
        "workers": workers,
        "elapsed_seconds": elapsed,
        "all_valid_permutations": all(ok for _, ok in results),
        "within_budget": elapsed <= PERF_BUDGET_SECONDS,
        "budget_seconds": PERF_BUDGET_SECONDS,
    }


def verify_defects_survive_shuffle(
    rounds: int = SHUFFLE_ROUNDS,
    seed: int = COVERAGE_SEED,
) -> dict:
    """每轮全打乱到场顺序后，7 处确认异味必须个个能按原袋号追回且内容不变。"""
    log = CuppingLog(generate_test_set())
    expected = {
        r.bag_id: r.taint for r in log.defect_records()
    }
    assert len(expected) == CONFIRMED_DEFECTS

    rng = random.Random(seed)
    start = time.perf_counter()
    for _ in range(rounds):
        log.shuffle_order(rng)
        # 按袋号回放：原编号一个不改，异味原样
        for bag_id, taint in expected.items():
            rec = log.get(bag_id)
            if rec.taint != taint or not rec.confirmed or rec.bag_id != bag_id:
                return {"rounds": rounds, "survived": False, "elapsed_seconds": time.perf_counter() - start}
        # 顺序位仍是 0..n-1 的完整排列
        order = log.order()
        if len(set(order)) != log.size:
            return {"rounds": rounds, "survived": False, "elapsed_seconds": time.perf_counter() - start}
    elapsed = time.perf_counter() - start

    final = {r.bag_id: r.taint for r in log.defect_records()}
    return {
        "rounds": rounds,
        "survived": final == expected,
        "defect_bag_ids": sorted(expected),
        "elapsed_seconds": elapsed,
    }
