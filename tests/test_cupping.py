import json
import random
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from cupping_qc import (
    CONFIRMED_DEFECTS,
    COVERAGE_BATCHES,
    COVERAGE_MAX,
    COVERAGE_MIN,
    PERF_BUDGET_SECONDS,
    SHUFFLE_ROUNDS,
    SHUFFLE_WORKERS,
    TESTSET_SIZE,
    CuppingLog,
    batch_stat,
    generate_test_set,
    stress_shuffle_throughput,
    verify_defects_survive_shuffle,
    wilson_interval,
)
from cupping_qc.validation import simulate_coverage
from cupping_qc.webapp import CuppingHandler, build_state
from cupping_qc.sealed import (
    INVENTORY_BUDGET_SECONDS,
    INVENTORY_RECORDS,
    INVENTORY_WORKERS,
    REQUIRED_CONSECUTIVE_NEGATIVES,
    SEALED_COVERAGE_BATCHES,
    SEALED_COVERAGE_MAX,
    SEALED_COVERAGE_MIN,
    Decision,
    Outcome,
    ReleaseGate,
    SampleRecord,
    SealedCanLedger,
    aggregate_sealed_inventory,
    generate_sampling_records,
    inventory_summary,
    rate_interval,
    simulate_sealed_coverage,
)


def neg(sample_id, can_id, sequence=None):
    seq = sample_id if sequence is None else sequence
    return SampleRecord(sample_id, can_id, sample_id, seq, True, Outcome.NEGATIVE)


def pos(sample_id, can_id, sequence=None):
    seq = sample_id if sequence is None else sequence
    return SampleRecord(sample_id, can_id, sample_id, seq, True, Outcome.POSITIVE)


def empty(sample_id, can_id, sequence=None):
    seq = sample_id if sequence is None else sequence
    return SampleRecord.empty(sample_id, can_id, sample_id, seq)



class TestTestSet(unittest.TestCase):
    def test_size_and_defect_count(self):
        recs = generate_test_set()
        self.assertEqual(len(recs), TESTSET_SIZE)
        defects = [r for r in recs if r.is_defect]
        self.assertEqual(len(defects), CONFIRMED_DEFECTS)

    def test_bag_ids_original_and_unique(self):
        recs = generate_test_set()
        ids = [r.bag_id for r in recs]
        self.assertEqual(ids, list(range(TESTSET_SIZE)))  # 原编号 0..9999 一个不改
        self.assertEqual(len(set(ids)), TESTSET_SIZE)

    def test_deterministic_seed(self):
        a = [(r.bag_id, r.taint) for r in generate_test_set()]
        b = [(r.bag_id, r.taint) for r in generate_test_set()]
        self.assertEqual(a, b)


class TestWilson(unittest.TestCase):
    def test_bounds_in_unit_interval(self):
        for k in range(0, 21):
            lo, hi = wilson_interval(k, 20)
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)
            self.assertLessEqual(lo, hi)

    def test_extremes(self):
        lo0, hi0 = wilson_interval(0, 1000)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        lo1, hi1 = wilson_interval(1000, 1000)
        self.assertLess(lo1, 1.0)
        self.assertEqual(hi1, 1.0)

    def test_interval_contains_sample_proportion(self):
        for k, n in ((1, 1000), (7, 10000), (50, 5000), (3, 300)):
            lo, hi = wilson_interval(k, n)
            self.assertLessEqual(lo, k / n)
            self.assertGreaterEqual(hi, k / n)

    def test_batch_stat_fields(self):
        s = batch_stat("B1", 1000, 7)
        self.assertEqual(s.n, 1000)
        self.assertEqual(s.defects, 7)
        self.assertAlmostEqual(s.rate, 0.007)
        self.assertLessEqual(s.ci_low, s.rate)
        self.assertGreaterEqual(s.ci_high, s.rate)


class TestShuffleAndTraceability(unittest.TestCase):
    def test_shuffle_changes_order_not_bag_ids(self):
        log = CuppingLog(generate_test_set())
        before = log.order()
        log.shuffle_order(random.Random(7))
        after = log.order()
        self.assertEqual(sorted(after), sorted(before))
        # 每个袋号回放出来的记录仍是原袋号
        for bag_id in after:
            self.assertEqual(log.get(bag_id).bag_id, bag_id)

    def test_set_order_rejects_foreign_ids(self):
        log = CuppingLog(generate_test_set())
        with self.assertRaises(ValueError):
            log.set_order(list(range(1, TESTSET_SIZE)) + [123456])

    def test_seven_defects_survive_600_shuffles(self):
        report = verify_defects_survive_shuffle(rounds=SHUFFLE_ROUNDS)
        self.assertTrue(report["survived"])
        self.assertEqual(len(report["defect_bag_ids"]), CONFIRMED_DEFECTS)
        self.assertEqual(report["rounds"], SHUFFLE_ROUNDS)

    def test_batches_partition_all_cups(self):
        log = CuppingLog(generate_test_set())
        log.shuffle_order(random.Random(11))
        batches = log.batches(1000)
        self.assertEqual(sum(len(b) for b in batches), TESTSET_SIZE)
        seen = [c.bag_id for b in batches for c in b]
        self.assertEqual(sorted(seen), list(range(TESTSET_SIZE)))


class TestCoverageValidation(unittest.TestCase):
    def test_coverage_in_required_band_and_deterministic(self):
        r1 = simulate_coverage(0.007)
        r2 = simulate_coverage(0.007)
        self.assertEqual(r1.n_batches, COVERAGE_BATCHES)
        self.assertEqual(r1.covered, r2.covered)  # 固定种子可重放
        self.assertGreaterEqual(r1.covered, COVERAGE_MIN)
        self.assertLessEqual(r1.covered, COVERAGE_MAX)
        self.assertTrue(r1.passes)
        # 明细里每批都带 95% 区间且标记是否包住真实值
        for d in r1.details:
            self.assertIn("ci_low", d)
            self.assertEqual(d["covered"], d["ci_low"] <= d["true_rate"] <= d["ci_high"])


class TestPerformance(unittest.TestCase):
    def test_600_rounds_under_3_seconds_four_workers(self):
        report = stress_shuffle_throughput()
        self.assertEqual(report["rounds"], SHUFFLE_ROUNDS)
        self.assertEqual(report["workers"], SHUFFLE_WORKERS)
        self.assertTrue(report["all_valid_permutations"])
        self.assertLessEqual(report["elapsed_seconds"], PERF_BUDGET_SECONDS)


class TestSealedDecisionRedLine(unittest.TestCase):
    def test_ten_negatives_with_one_pending_never_auto_releases(self):
        gate = ReleaseGate()
        records = [neg(i, can_id=1) for i in range(REQUIRED_CONSECUTIVE_NEGATIVES)]
        # 中间夹一条还没做的复检
        records.insert(5, empty(999, can_id=1, sequence=5))
        self.assertEqual(gate.decide(records), Decision.HOLD)

    def test_ten_negatives_alone_release(self):
        gate = ReleaseGate()
        records = [neg(i, can_id=1) for i in range(REQUIRED_CONSECUTIVE_NEGATIVES)]
        self.assertEqual(gate.decide(records), Decision.RELEASE)

    def test_any_positive_seals_even_with_pending(self):
        gate = ReleaseGate()
        records = [neg(i, can_id=1) for i in range(REQUIRED_CONSECUTIVE_NEGATIVES)]
        records.append(pos(500, can_id=1))
        records.append(empty(501, can_id=1))
        self.assertEqual(gate.decide(records), Decision.SEAL)

    def test_pending_blocks_release_regardless_of_count(self):
        gate = ReleaseGate(required_negatives=3)
        records = [neg(i, can_id=1) for i in range(30)] + [empty(100, can_id=1)]
        self.assertEqual(gate.decide(records), Decision.HOLD)


class TestEmptyRecordStats(unittest.TestCase):
    def test_empty_records_do_not_shrink_interval_width(self):
        base = [neg(i, 0) for i in range(120)] + [pos(120, 0)]
        stuffed = base + [empty(1000 + i, 0) for i in range(500)]
        a = rate_interval(base)
        b = rate_interval(stuffed)
        self.assertEqual(a.n, b.n)                 # 空记录不进分母
        self.assertAlmostEqual(a.ci_low, b.ci_low)
        self.assertAlmostEqual(a.ci_high, b.ci_high)
        self.assertEqual(a.width, b.width)
        self.assertEqual(b.excluded_empty, 500)

    def test_empty_records_still_traceable_to_can(self):
        ledger = SealedCanLedger([neg(0, can_id=7)])
        cup_before = 0
        self.assertEqual(ledger.trace(cup_before)["can_id"], 7)
        result = ledger.register_recup(cup_before, outcome=None, done=False)
        new_cup = result["registered"]["cup_id"]
        self.assertFalse(result["registered"]["done"])
        self.assertEqual(ledger.trace(new_cup)["can_id"], 7)
        self.assertIn(new_cup, ledger.cup_to_can())


class TestRegisterRecup(unittest.TestCase):
    def test_trace_suspect_cup_then_register_negative(self):
        ledger = SealedCanLedger([pos(0, can_id=3)])
        self.assertEqual(ledger.decide(3), Decision.SEAL)
        cup = 0
        result = ledger.register_recup(cup, outcome=Outcome.NEGATIVE)
        self.assertEqual(result["can_id"], 3)
        self.assertEqual(len(ledger.can_records(3)), 2)
        # 还有阳性在册，仍封存
        self.assertEqual(ledger.decide(3), Decision.SEAL)

    def test_register_enough_negatives_after_clearing(self):
        # 一个干净罐：登记满 10 次阴性后放行；再补一条空记录又回到待定
        ledger = SealedCanLedger([neg(i, can_id=9) for i in range(9)])
        self.assertEqual(ledger.decide(9), Decision.HOLD)
        ledger.register_recup(0, outcome="negative")
        self.assertEqual(ledger.decide(9), Decision.RELEASE)
        ledger.register_recup(0, outcome=None, done=False)
        self.assertEqual(ledger.decide(9), Decision.HOLD)

    def test_unknown_cup_raises(self):
        ledger = SealedCanLedger([neg(0, can_id=1)])
        with self.assertRaises(KeyError):
            ledger.trace(12345)
        with self.assertRaises(KeyError):
            ledger.register_recup(12345, outcome="negative")


class TestSealedCoverage(unittest.TestCase):
    def test_coverage_lands_in_required_band(self):
        report = simulate_sealed_coverage(0.007)
        self.assertEqual(report.n_batches, SEALED_COVERAGE_BATCHES)
        self.assertGreaterEqual(report.covered, SEALED_COVERAGE_MIN)
        self.assertLessEqual(report.covered, SEALED_COVERAGE_MAX)
        self.assertTrue(report.passes)

    def test_coverage_deterministic(self):
        self.assertEqual(simulate_sealed_coverage(0.007).covered,
                         simulate_sealed_coverage(0.007).covered)

    def test_empty_records_do_not_change_coverage(self):
        clean = simulate_sealed_coverage(0.007, empty_ratio=0.0)
        littered = simulate_sealed_coverage(0.007, empty_ratio=0.2)
        self.assertEqual(clean.covered, littered.covered)
        for c, l in zip(clean.details, littered.details):
            self.assertAlmostEqual(c["width"], l["width"])
            self.assertEqual(c["covered"], l["covered"])


class TestInventoryAggregation(unittest.TestCase):
    def test_parallel_matches_single_process(self):
        records = generate_sampling_records(n_cans=500, samples_per_can=5)
        serial = inventory_summary(records)
        parallel = aggregate_sealed_inventory(records, workers=2)
        self.assertEqual(parallel["sealed"], serial["sealed"])
        self.assertEqual(parallel["released"], serial["released"])
        self.assertEqual(parallel["held"], serial["held"])
        self.assertEqual(parallel["total_cans"], serial["total_cans"])

    def test_180k_records_under_budget_two_cores(self):
        records = generate_sampling_records()
        self.assertEqual(len(records), INVENTORY_RECORDS)
        report = aggregate_sealed_inventory(records, workers=INVENTORY_WORKERS)
        self.assertEqual(report["workers"], INVENTORY_WORKERS)
        self.assertTrue(report["within_budget"])
        self.assertLess(report["elapsed_seconds"], INVENTORY_BUDGET_SECONDS)
        self.assertEqual(report["total_cans"], 18_000)


class TestSealedWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), CuppingHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path, body):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_sealed_state_has_rate_and_inventory(self):
        s = self._get("/api/sealed/state")
        self.assertIn("rate", s)
        self.assertLessEqual(s["rate"]["ci_low"], s["rate"]["rate"])
        self.assertGreaterEqual(s["rate"]["ci_high"], s["rate"]["rate"])
        for key in ("sealed", "released", "held", "total_cans"):
            self.assertIn(key, s["inventory"])
        self.assertEqual(s["inventory"]["total_cans"], 2000)

    def test_trace_unknown_cup_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/sealed/trace?cup_id=99999999")
        self.assertEqual(ctx.exception.code, 404)

    def test_register_recup_returns_decision(self):
        s = self._get("/api/sealed/state")
        cup = s["suspects"][0]["cup_id"]
        result = self._post("/api/sealed/recup", {"cup_id": cup, "outcome": "negative"})
        self.assertEqual(result["can_id"], s["suspects"][0]["can_id"])
        self.assertIn(result["decision"], {"seal", "release", "hold"})

    def test_empty_recup_keeps_n_and_traceable(self):
        s = self._get("/api/sealed/state")
        cup = s["suspects"][0]["cup_id"]
        before_n = s["rate"]["n"]
        result = self._post("/api/sealed/recup", {"cup_id": cup, "done": False, "outcome": None})
        self.assertFalse(result["registered"]["done"])
        after = self._get("/api/sealed/state")
        self.assertEqual(after["rate"]["n"], before_n)  # 空记录不进分母
        traced = self._get(f"/api/sealed/trace?cup_id={result['registered']['cup_id']}")
        self.assertEqual(traced["can_id"], result["can_id"])


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), CuppingHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_state_original_order(self):
        state = self._get("/api/state?batch_size=1000")
        self.assertEqual(state["total"], TESTSET_SIZE)
        self.assertEqual(len(state["defects"]), CONFIRMED_DEFECTS)
        self.assertEqual(len(state["batches"]), 10)
        self.assertEqual(sum(b["defects"] for b in state["batches"]), CONFIRMED_DEFECTS)
        for b in state["batches"]:
            self.assertLessEqual(b["ci_low"], b["rate"])
            self.assertGreaterEqual(b["ci_high"], b["rate"])

    def test_shuffled_state_keeps_bag_ids_and_defects(self):
        s1 = self._get("/api/state?batch_size=1000&shuffle_seed=20261211")
        s2 = self._get("/api/state?batch_size=1000&shuffle_seed=20261211")
        self.assertEqual([c["bag_id"] for c in s1["cups"]],
                         [c["bag_id"] for c in s2["cups"]])  # 同种子同顺序
        self.assertEqual(sorted(c["bag_id"] for c in s1["cups"]), list(range(TESTSET_SIZE)))
        self.assertEqual(sorted(d["bag_id"] for d in s1["defects"]),
                         sorted(d["bag_id"] for d in s2["defects"]))

    def test_build_state_traceable_after_shuffle(self):
        state = build_state(batch_size=500, shuffle_seed=42)
        defects_by_bag = {d["bag_id"]: d["taint"] for d in state["defects"]}
        cups_by_bag = {c["bag_id"]: c for c in state["cups"]}
        for bag_id, taint in defects_by_bag.items():
            self.assertEqual(cups_by_bag[bag_id]["taint"], taint)
            self.assertTrue(cups_by_bag[bag_id]["confirmed"])

    def test_index_served(self):
        html = urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}/", timeout=10).read().decode("utf-8")
        self.assertIn("杯测检查窗口", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
