import json
import random
import threading
import unittest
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
