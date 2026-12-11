"""杯测记录模型与测试集生成。

测试集：10000 杯盲样，其中 7 杯带确认异味。
原编号（袋号 bag_id）在生成后永不修改；打乱只改变到场顺序，记录本身按袋号索引。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

# 杯测常见确认异味（SCA 风味缺陷大类）
DEFECT_TAINTS = (
    "酚类/药水味",
    "霉味/土腥味",
    "发酵酸/过度发酵",
    "陈豆味/纸箱味",
    "马铃薯瑕疵味(PTP)",
    "酸败/油脂氧化味",
    "洋葱/橡胶污染味",
)

TESTSET_SIZE = 10_000
CONFIRMED_DEFECTS = 7
TESTSET_SEED = 20261211


@dataclass(frozen=True)
class CupRecord:
    bag_id: int          # 原袋号，生成后不可变
    sequence: int        # 杯测到场顺序位（重排后会变）
    taint: str | None    # 确认异味名称；无缺陷为 None
    confirmed: bool      # 是否经感官小组确认

    @property
    def is_defect(self) -> bool:
        return self.taint is not None

    def as_dict(self) -> dict:
        return {
            "bag_id": self.bag_id,
            "sequence": self.sequence,
            "taint": self.taint,
            "confirmed": self.confirmed,
        }


def generate_test_set(
    size: int = TESTSET_SIZE,
    n_defects: int = CONFIRMED_DEFECTS,
    seed: int = TESTSET_SEED,
) -> list[CupRecord]:
    """生成固定随机种子的 1 万杯盲样，7 个确认异味散落在不同袋号上。"""
    if n_defects > size:
        raise ValueError("缺陷数不能超过总杯数")
    rng = random.Random(seed)
    defect_bags = sorted(rng.sample(range(size), n_defects))
    records: list[CupRecord] = []
    for bag_id in range(size):
        if bag_id in defect_bags:
            taint = DEFECT_TAINTS[defect_bags.index(bag_id) % len(DEFECT_TAINTS)]
            records.append(CupRecord(bag_id, bag_id, taint, True))
        else:
            records.append(CupRecord(bag_id, bag_id, None, False))
    return records


class CuppingLog:
    """按袋号保存的杯测日志，支持按袋号回放与批次切分。"""

    def __init__(self, records: list[CupRecord]):
        # 以袋号为主键：无论顺序怎么打乱，记录都追得回原编号
        self._by_bag: dict[int, CupRecord] = {r.bag_id: r for r in records}
        self._order: list[int] = [r.bag_id for r in records]

    @property
    def size(self) -> int:
        return len(self._by_bag)

    def order(self) -> list[int]:
        """当前到场顺序下的袋号序列（副本）。"""
        return list(self._order)

    def get(self, bag_id: int) -> CupRecord:
        return self._by_bag[bag_id]

    def replay(self, bag_id: int) -> dict:
        """按袋号回放单杯异味记录。"""
        return self._by_bag[bag_id].as_dict()

    def defect_records(self) -> list[CupRecord]:
        return [self._by_bag[b] for b in self._order if self._by_bag[b].is_defect]

    def batches(self, batch_size: int) -> list[list[CupRecord]]:
        """按当前到场顺序把杯子切成等大批（最后一批可能较小）。"""
        out: list[list[CupRecord]] = []
        for start in range(0, len(self._order), batch_size):
            ids = self._order[start:start + batch_size]
            out.append([self._by_bag[b] for b in ids])
        return out

    def shuffle_order(self, rng: random.Random) -> None:
        """只打乱到场顺序，袋号 -> 记录的映射原封不动。"""
        rng.shuffle(self._order)
        self._sync_sequence()

    def set_order(self, ordered_bag_ids: list[int]) -> None:
        if sorted(ordered_bag_ids) != sorted(self._by_bag.keys()):
            raise ValueError("新顺序必须是同一批袋号的一个排列")
        self._order = list(ordered_bag_ids)
        self._sync_sequence()

    def _sync_sequence(self) -> None:
        for seq, bag_id in enumerate(self._order):
            rec = self._by_bag[bag_id]
            # frozen dataclass：重建带新 sequence 的记录，主键 bag_id/taint 不变
            self._by_bag[bag_id] = CupRecord(rec.bag_id, seq, rec.taint, rec.confirmed)
