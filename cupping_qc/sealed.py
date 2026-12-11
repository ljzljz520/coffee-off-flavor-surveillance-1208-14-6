"""封罐复检与放行台。

业务链路：检验员在杯测中发现可疑杯 -> 按杯号追回原罐 -> 在该罐上登记新取样
与独立复杯结果 -> 放行台据此拍板「封存 / 放行 / 待定」。

两条硬约束贯穿全模块：

1. 安全红线：只要原罐上还存在「未做」的复检，哪怕另有连续 10 次阴性，也绝不
   自动放行（判定为待定）。
2. 空记录不缩窄区间：没做成的复检若被记成空记录，它不进入异味率的分母，因而
   不会让 Wilson 区间凭空变窄；但空记录仍绑定原罐号，可随时追回。
"""
from __future__ import annotations

import multiprocessing as mp
import random
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional

from .stats import wilson_interval

# —— 放行安全红线 ——
REQUIRED_CONSECUTIVE_NEGATIVES = 10

# —— 封样覆盖率校验（200 批已知浓度独立封样，命中批次须落在 184..196）——
SEALED_COVERAGE_BATCHES = 200
SEALED_COVERAGE_MIN = 184
SEALED_COVERAGE_MAX = 196
SEALED_BATCH_SIZE = 1000
SEALED_COVERAGE_SEED = 20261211

# —— 实封库存聚合性能（双核，18 万条，少于 950 毫秒）——
INVENTORY_RECORDS = 180_000
INVENTORY_CANS = 18_000
INVENTORY_SAMPLES_PER_CAN = 10
INVENTORY_WORKERS = 2
INVENTORY_BUDGET_SECONDS = 0.95
INVENTORY_SEED = 20261211


class Outcome(str, Enum):
    NEGATIVE = "negative"
    POSITIVE = "positive"


class Decision(str, Enum):
    RELEASE = "release"
    SEAL = "seal"
    HOLD = "hold"


def _coerce_outcome(value: Outcome | str | bool | None) -> Optional[Outcome]:
    if value is None or isinstance(value, Outcome):
        return value
    if isinstance(value, bool):
        return Outcome.POSITIVE if value else Outcome.NEGATIVE
    text = str(value).strip().lower()
    if text in ("positive", "pos", "阳性", "1", "true"):
        return Outcome.POSITIVE
    if text in ("negative", "neg", "阴性", "0", "false"):
        return Outcome.NEGATIVE
    if text in ("", "empty", "pending", "未检", "空"):
        return None
    raise ValueError(f"无法识别的复杯结果: {value!r}")


@dataclass(frozen=True)
class SampleRecord:
    """一条取样记录。done=False / outcome=None 表示「压根没做」的空记录。"""

    sample_id: int
    can_id: int
    cup_id: int
    sequence: int
    done: bool
    outcome: Optional[Outcome] = None

    def __post_init__(self) -> None:
        if self.done and self.outcome is None:
            raise ValueError("已完成的取样必须有阴性/阳性结果")
        if not self.done and self.outcome is not None:
            raise ValueError("未完成的取样不能带结果")

    @property
    def is_effective(self) -> bool:
        """空记录不算有效证据，不进入异味率统计。"""
        return self.done and self.outcome is not None

    @property
    def is_positive(self) -> bool:
        return self.outcome is Outcome.POSITIVE

    @classmethod
    def empty(cls, sample_id: int, can_id: int, cup_id: int, sequence: int) -> "SampleRecord":
        return cls(sample_id, can_id, cup_id, sequence, False, None)

    def as_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "can_id": self.can_id,
            "cup_id": self.cup_id,
            "sequence": self.sequence,
            "done": self.done,
            "outcome": self.outcome.value if self.outcome is not None else None,
            "effective": self.is_effective,
        }


@dataclass(frozen=True)
class RateEstimate:
    n: int                 # 有效取样数（空记录不计入）
    positives: int
    rate: float
    ci_low: float
    ci_high: float
    excluded_empty: int    # 被排除的空记录数

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "positives": self.positives,
            "rate": self.rate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "width": self.width,
            "excluded_empty": self.excluded_empty,
        }


class ReleaseGate:
    """放行台判定。"""

    def __init__(self, required_negatives: int = REQUIRED_CONSECUTIVE_NEGATIVES):
        self.required_negatives = required_negatives

    def decide(self, records: Iterable[SampleRecord]) -> Decision:
        recs = list(records)
        if any(r.is_effective and r.is_positive for r in recs):
            return Decision.SEAL
        # 安全红线：只要夹着一条未完成的复检，就绝不自动放行。
        if any(not r.is_effective for r in recs):
            return Decision.HOLD
        effective = [r for r in recs if r.is_effective]
        if len(effective) >= self.required_negatives:
            return Decision.RELEASE
        return Decision.HOLD


DEFAULT_GATE = ReleaseGate()


def rate_interval(records: Iterable[SampleRecord]) -> RateEstimate:
    """低频异味率的 Wilson 95% 区间；空记录被排除，区间宽度不因空记录缩窄。"""
    recs = list(records)
    effective = [r for r in recs if r.is_effective]
    n = len(effective)
    k = sum(1 for r in effective if r.is_positive)
    lo, hi = wilson_interval(k, n)
    return RateEstimate(
        n=n,
        positives=k,
        rate=(k / n) if n else 0.0,
        ci_low=lo,
        ci_high=hi,
        excluded_empty=len(recs) - n,
    )


def trace_cups_to_cans(records: Iterable[SampleRecord]) -> dict[int, int]:
    """杯号 -> 原罐号。空记录同样在册，保证没做成的复检也追得回原罐。"""
    return {r.cup_id: r.can_id for r in records}


def _reduce_records(records: Iterable[SampleRecord]) -> dict[int, list]:
    """单进程归约：罐号 -> [是否有阳性, 是否有空记录, 有效取样数]。"""
    agg: dict[int, list] = {}
    for r in records:
        state = agg.get(r.can_id)
        if state is None:
            state = [False, False, 0]
            agg[r.can_id] = state
        if r.is_effective:
            state[2] += 1
            if r.is_positive:
                state[0] = True
        else:
            state[1] = True
    return agg


def _merge_reductions(parts: list[dict[int, list]]) -> dict[int, list]:
    merged: dict[int, list] = {}
    for part in parts:
        for can_id, (pos, pending, count) in part.items():
            cur = merged.get(can_id)
            if cur is None:
                merged[can_id] = [pos, pending, count]
            else:
                cur[0] = cur[0] or pos
                cur[1] = cur[1] or pending
                cur[2] += count
    return merged


def _decide_from_state(pos: bool, pending: bool, count: int, required: int) -> Decision:
    if pos:
        return Decision.SEAL
    if pending:
        return Decision.HOLD
    if count >= required:
        return Decision.RELEASE
    return Decision.HOLD


def _summarize(agg: dict[int, list], gate: ReleaseGate) -> dict:
    sealed = released = held = 0
    for pos, pending, count in agg.values():
        decision = _decide_from_state(pos, pending, count, gate.required_negatives)
        if decision is Decision.SEAL:
            sealed += 1
        elif decision is Decision.RELEASE:
            released += 1
        else:
            held += 1
    return {
        "total_cans": len(agg),
        "sealed": sealed,
        "released": released,
        "held": held,
    }


def inventory_summary(records: Iterable[SampleRecord], gate: ReleaseGate = DEFAULT_GATE) -> dict:
    """单进程汇出实封库存（罐口径）。"""
    return _summarize(_reduce_records(records), gate)


def aggregate_sealed_inventory(
    records: Iterable[SampleRecord],
    workers: int = INVENTORY_WORKERS,
    gate: ReleaseGate = DEFAULT_GATE,
    budget_seconds: float = INVENTORY_BUDGET_SECONDS,
) -> dict:
    """双核从大批取样记录里汇出实封库存，并给出耗时是否达标。"""
    start = time.perf_counter()
    materialized = list(records)
    workers = max(1, int(workers))

    if workers == 1 or len(materialized) < workers * 64:
        agg = _reduce_records(materialized)
    else:
        chunks = _split_evenly(materialized, workers)
        with mp.Pool(processes=workers) as pool:
            parts = pool.map(_reduce_records, chunks)
        agg = _merge_reductions(parts)

    elapsed = time.perf_counter() - start
    summary = _summarize(agg, gate)
    summary.update({
        "records": len(materialized),
        "workers": workers,
        "sealed_inventory": summary["sealed"],
        "elapsed_seconds": elapsed,
        "within_budget": elapsed < budget_seconds,
        "budget_seconds": budget_seconds,
    })
    return summary


def _split_evenly(items: list, parts: int) -> list[list]:
    n = len(items)
    base, extra = divmod(n, parts)
    chunks = []
    start = 0
    for i in range(parts):
        end = start + base + (1 if i < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def generate_sampling_records(
    n_cans: int = INVENTORY_CANS,
    samples_per_can: int = INVENTORY_SAMPLES_PER_CAN,
    seed: int = INVENTORY_SEED,
    positive_rate: float = 0.004,
    empty_rate: float = 0.05,
) -> list[SampleRecord]:
    """生成固定种子的取样记录；少量空记录代表没做成的复检。"""
    rng = random.Random(seed)
    records: list[SampleRecord] = []
    sample_id = 0
    for can_id in range(n_cans):
        for sequence in range(samples_per_can):
            cup_id = sample_id
            if rng.random() < empty_rate:
                records.append(SampleRecord.empty(sample_id, can_id, cup_id, sequence))
            else:
                outcome = Outcome.POSITIVE if rng.random() < positive_rate else Outcome.NEGATIVE
                records.append(SampleRecord(sample_id, can_id, cup_id, sequence, True, outcome))
            sample_id += 1
    return records


@dataclass
class SealedCoverageReport:
    true_rate: float
    batch_n: int
    n_batches: int
    covered: int
    passes: bool
    details: list[dict]

    def as_dict(self) -> dict:
        return {
            "true_rate": self.true_rate,
            "batch_n": self.batch_n,
            "n_batches": self.n_batches,
            "covered": self.covered,
            "passes": self.passes,
            "min_required": SEALED_COVERAGE_MIN,
            "max_required": SEALED_COVERAGE_MAX,
        }


def simulate_sealed_coverage(
    true_rate: float = 0.007,
    batch_n: int = SEALED_BATCH_SIZE,
    n_batches: int = SEALED_COVERAGE_BATCHES,
    seed: int = SEALED_COVERAGE_SEED,
    empty_ratio: float = 0.0,
) -> SealedCoverageReport:
    """盲放 n_batches 批已知浓度的独立封样，统计 Wilson 95% 区间命中真值的批数。

    empty_ratio>0 时混入没做成的空记录；由于空记录被排除在分母之外，覆盖率与
    区间宽度都不会因其而改变。
    """
    rng = random.Random(seed)
    details: list[dict] = []
    covered = 0
    n_empty = int(round(batch_n * empty_ratio)) if empty_ratio > 0.0 else 0
    for b in range(n_batches):
        records: list[SampleRecord] = []
        for i in range(batch_n):
            outcome = Outcome.POSITIVE if rng.random() < true_rate else Outcome.NEGATIVE
            records.append(SampleRecord(i, i, i, i, True, outcome))
        # 空记录是在有效取样之外额外登记的：不进分母，因而不改变覆盖率与区间宽度。
        for j in range(n_empty):
            records.append(SampleRecord.empty(batch_n + j, batch_n + j, batch_n + j, batch_n + j))
        est = rate_interval(records)
        hit = est.ci_low <= true_rate <= est.ci_high
        covered += int(hit)
        details.append({
            "batch_id": f"SEAL-{b:04d}",
            **est.as_dict(),
            "true_rate": true_rate,
            "covered": hit,
        })
    return SealedCoverageReport(
        true_rate=true_rate,
        batch_n=batch_n,
        n_batches=n_batches,
        covered=covered,
        passes=SEALED_COVERAGE_MIN <= covered <= SEALED_COVERAGE_MAX,
        details=details,
    )


class SealedCanLedger:
    """可变的封罐复检台账：追回原罐、登记取样/复杯、拍板封存或放行。"""

    def __init__(self, records: Iterable[SampleRecord], gate: ReleaseGate = DEFAULT_GATE):
        self._lock = threading.RLock()
        self._gate = gate
        self._records: list[SampleRecord] = []
        self._by_can: dict[int, list[SampleRecord]] = {}
        self._cup_to_can: dict[int, int] = {}
        self._next_sample_id = 0
        self._next_cup_id = 0
        self._next_sequence: dict[int, int] = {}
        for record in records:
            self._append(record)

    def _append(self, record: SampleRecord) -> None:
        self._records.append(record)
        self._by_can.setdefault(record.can_id, []).append(record)
        self._cup_to_can[record.cup_id] = record.can_id
        self._next_sample_id = max(self._next_sample_id, record.sample_id + 1)
        self._next_cup_id = max(self._next_cup_id, record.cup_id + 1)
        prev = self._next_sequence.get(record.can_id, 0)
        self._next_sequence[record.can_id] = max(prev, record.sequence + 1)

    def trace_can(self, cup_id: int) -> int:
        with self._lock:
            return self._cup_to_can[cup_id]

    @property
    def required_negatives(self) -> int:
        return self._gate.required_negatives

    def can_records(self, can_id: int) -> list[SampleRecord]:
        with self._lock:
            return sorted(self._by_can.get(can_id, []), key=lambda r: r.sequence)

    def decide(self, can_id: int) -> Decision:
        return self._gate.decide(self.can_records(can_id))

    def trace(self, cup_id: int) -> dict:
        """可疑杯 -> 原罐：列出该罐全部取样记录与当前拍板。"""
        with self._lock:
            can_id = self._cup_to_can[cup_id]
            records = sorted(self._by_can[can_id], key=lambda r: r.sequence)
            return {
                "cup_id": cup_id,
                "can_id": can_id,
                "decision": self._gate.decide(records).value,
                "records": [r.as_dict() for r in records],
            }

    def register_recup(
        self,
        cup_id: int,
        outcome: Outcome | str | bool | None = None,
        done: bool = True,
    ) -> dict:
        """顺着可疑杯追回原罐，登记一次新的独立复杯。

        outcome=None 且 done=False 即「没做成」的空记录：它不缩窄区间，但仍绑定
        原罐，之后依旧可由新杯号追回。
        """
        resolved = _coerce_outcome(outcome)
        if resolved is None or not done:
            done = False
            resolved = None
        with self._lock:
            can_id = self._cup_to_can[cup_id]
            sample_id = self._next_sample_id
            new_cup = self._next_cup_id
            sequence = self._next_sequence.get(can_id, 0)
            record = SampleRecord(sample_id, can_id, new_cup, sequence, done, resolved)
            self._append(record)
            decision = self._gate.decide(self._by_can[can_id]).value
        return {
            "registered": record.as_dict(),
            "can_id": can_id,
            "decision": decision,
        }

    def rate_estimate(self) -> RateEstimate:
        with self._lock:
            return rate_interval(self._records)

    def inventory(self) -> dict:
        with self._lock:
            return inventory_summary(self._records, self._gate)

    def cup_to_can(self) -> dict[int, int]:
        with self._lock:
            return dict(self._cup_to_can)

    def positive_records(self, limit: int | None = None) -> list[dict]:
        """有效阳性取样（可疑杯），便于检验员顺着追踪回原罐。"""
        with self._lock:
            rows = []
            for r in self._records:
                if r.is_effective and r.is_positive:
                    rows.append(r.as_dict())
                    if limit is not None and len(rows) >= limit:
                        break
            return rows

    def size(self) -> int:
        with self._lock:
            return len(self._records)
