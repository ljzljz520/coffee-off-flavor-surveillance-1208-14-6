"""比例的 95% 置信区间与批次统计。

杯测异味是低频二项事件，普通 Wald 区间在 k 很小时会越界且覆盖率失真，
这里统一用 Wilson score 区间，覆盖率在低频场景下更稳。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

Z_95 = 1.959963984540054  # 标准正态 0.975 分位数


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """k 个阳性 / n 次试验的 Wilson 95% 区间，返回 (下界, 上界)。"""
    if n <= 0:
        return 0.0, 0.0
    if k == 0:
        return 0.0, z * z / (n + z * z)
    if k == n:
        return n / (n + z * z), 1.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return lo, hi


@dataclass(frozen=True)
class BatchStat:
    batch_id: str
    n: int
    defects: int
    rate: float
    ci_low: float
    ci_high: float

    def as_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "n": self.n,
            "defects": self.defects,
            "rate": self.rate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
        }


def batch_stat(batch_id: str, n: int, defects: int) -> BatchStat:
    lo, hi = wilson_interval(defects, n)
    return BatchStat(
        batch_id=batch_id,
        n=n,
        defects=defects,
        rate=(defects / n) if n else 0.0,
        ci_low=lo,
        ci_high=hi,
    )
