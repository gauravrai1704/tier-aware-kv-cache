"""Unit tests for apf_bench (no model download needed)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from apf_bench.evaluate import evaluate_trace, legacy_self_reported_accuracy, select  # noqa: E402
from apf_bench.predictors import H2O, Oracle, PrevStep, SinkWindow  # noqa: E402


def _trace(T=6, L=2, H=2, B=20, hot=7, seed=0):
    """Attention focused on one 'needle' block plus noise, on every head."""
    rng = np.random.default_rng(seed)
    m = rng.random((T, L, H, B)).astype(np.float32) * 0.01
    m[..., hot] = 1.0
    m /= m.sum(-1, keepdims=True)
    return {"mass": m, "quest": m.copy(), "xlayer": m.copy(),
            "nblocks": np.full(T, B, np.int32), "meta": {"workload": "unit", "model": "none"}}


class TestSelect(unittest.TestCase):
    def test_exact_k_per_group(self):
        s = np.random.default_rng(1).random((3, 2, 10))
        for g in ("head", "layer", "block"):
            keep = select(s, 10, 4, g, "mass", keep_recent=1)
            self.assertTrue((keep.sum(-1) == 4).all(), g)
            self.assertTrue(keep[..., -1].all(), "tail block must be resident")

    def test_shared_selection_is_shared(self):
        s = np.random.default_rng(2).random((3, 2, 10))
        keep = select(s, 10, 3, "block", "rank", keep_recent=0)
        self.assertTrue((keep == keep[0, 0]).all())


class TestMetrics(unittest.TestCase):
    def test_oracle_and_history_find_needle(self):
        tr = _trace()
        res = evaluate_trace(tr, [Oracle(), PrevStep(), H2O(), SinkWindow()], [0.1], [1], ["head"],
                             keep_recent=1, warmup=1)
        mean = {k[3]: np.concatenate(v["mass"]).mean() for k, v in res.items()}
        self.assertGreater(mean["oracle"], 0.9)
        self.assertGreater(mean["prev_step"], 0.9)
        self.assertGreater(mean["h2o_cumulative"], 0.9)
        # the needle sits mid-context: sinks + recency miss it
        self.assertLess(mean["sink_window"], 0.2)

    def test_recall_bounded(self):
        res = evaluate_trace(_trace(), [Oracle(), SinkWindow()], [0.05, 0.5], [1], ["head", "block"],
                             warmup=1)
        for v in res.values():
            x = np.concatenate(v["mass"])
            self.assertTrue(((x >= 0) & (x <= 1 + 1e-5)).all())


class TestLegacyAPFAccuracyBookkeeping(unittest.TestCase):
    def test_hits_counted_without_prefetch(self):
        """Documents the bug in policies/speculative_prefetcher.py.

        ``record_actual_access`` counts every accessed block as a hit, whether or
        not it was prefetched, so ``prefetch_accuracy`` is not bounded by 1.
        """
        from policies.speculative_prefetcher import AttentionPatternForecaster

        apf = AttentionPatternForecaster(request_id=0, block_ids=list(range(32)))
        decision = apf.observe(np.full(32, 1 / 32, np.float32))
        never_prefetched = [b for b in range(32) if b not in decision.block_ids][:5]
        apf.record_actual_access(never_prefetched)
        self.assertEqual(apf.prefetch_hits, len(never_prefetched))   # counted as hits anyway

    def test_self_reported_accuracy_runs(self):
        acc = legacy_self_reported_accuracy(_trace(T=20, B=40), budget=0.5)
        self.assertGreaterEqual(acc, 0.0)


class TestSparseController(unittest.TestCase):
    def _ctrl(self, policy="prev_step", gran="head", budget=0.25):
        from apf_bench.sparse_eval import SparseController
        return SparseController(policy, budget, 1, gran, n_layers=2, n_kv=2, block_size=16, max_blocks=12)

    def test_keep_mask_size_and_tail(self):
        c = self._ctrl()
        m = c.keep_mask(np.random.default_rng(0).random((2, 8)), 8)
        self.assertTrue((m.sum(-1) == 2).all())          # ceil(0.25 * 8)
        self.assertTrue(m[:, -1].all())                  # current block always kept

    def test_history_uses_only_observed_steps(self):
        c = self._ctrl()
        self.assertIsNone(c._history(0, 8))              # nothing observed yet
        c.cur[0, :, 3] = 1.0
        c.end_step()
        h = c._history(0, 10)
        self.assertEqual(h.shape, (2, 10))
        self.assertTrue((h[:, 3] == 1.0).all() and h[:, 8:].sum() == 0)

    def test_prefill_seed_used_before_first_step(self):
        from apf_bench.sparse_eval import SparseController
        seed = np.zeros((2, 2, 12), np.float32)
        seed[:, :, 6] = 1.0                              # needle seen during prefill
        for pol in ("prev_step", "h2o_cumulative", "ema_0.5"):
            c = SparseController(pol, 0.25, 1, "head", 2, 2, 16, 12, seed=seed)
            keep = c.keep_mask(c._history(0, 8), 8)
            self.assertTrue(keep[:, 6].all(), pol)
        c = SparseController("h2o_cumulative", 0.25, 1, "head", 2, 2, 16, 12, seed=seed)
        c.end_step()                                     # a step that attended nowhere
        self.assertTrue((c._history(0, 8)[:, 6] == 1.0).all())   # seed persists in the accumulator

    def test_block_granularity_shared_across_layers(self):
        c = self._ctrl(gran="block")
        c.cur[0, 0, 2] = 1.0
        c.cur[1, 1, 5] = 1.0
        c.end_step()
        np.testing.assert_allclose(c._history(0, 8), c._history(1, 8))


if __name__ == "__main__":
    unittest.main()
