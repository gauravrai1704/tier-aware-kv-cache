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


class TestAPFv2(unittest.TestCase):
    def _v2(self, **kw):
        from policies.apf_v2 import APFv2, APFv2Config
        return APFv2(APFv2Config(sketch_channels=None, **kw), n_layers=2, n_kv=2)

    def test_budget_forced_and_union(self):
        v2 = self._v2(combine="quota", spec_share=0.5)
        nb, k = 20, 6
        spec = np.zeros((2, nb), np.float32); spec[:, 9] = 1.0; spec[:, 10] = 0.5
        temp = np.zeros((2, nb), np.float32); temp[:, 4] = 1.0; temp[:, 5] = 0.5
        keep = v2.select(spec, temp, nb, k)
        self.assertTrue((keep.sum(-1) == k).all())
        self.assertTrue(keep[:, 0].all() and keep[:, -1].all())       # sink + current block
        self.assertTrue(keep[:, [9, 10, 4, 5]].all())                 # both sources represented

    def test_speculation_recovers_block_history_never_saw(self):
        """The failure mode of history-only predictors: block 7 has no observed mass."""
        v2 = self._v2()                                   # default max-combination
        spec = np.zeros((2, 16), np.float32); spec[:, 7] = 1.0
        keep = v2.select(spec, np.zeros((2, 16), np.float32), 16, 4)
        self.assertTrue(keep[:, 7].all())

    def test_rope_pairs_weighted_by_query(self):
        from policies.apf_v2 import rope_pair_channels
        imp = np.ones((1, 8), np.float32); imp[0, 1] = 5.0; imp[0, 5] = 5.0
        self.assertEqual(rope_pair_channels(imp, 2).tolist(), [[1, 5]])
        self.assertEqual(rope_pair_channels(imp, 4).shape, (1, 4))

    def test_seed_and_ema(self):
        from policies.apf_v2 import APFv2, APFv2Config
        seed = np.zeros((2, 2, 8), np.float32); seed[:, :, 3] = 1.0
        v2 = APFv2(APFv2Config(sketch_channels=None, ema_alpha=0.5), 2, 2, seed=seed)
        self.assertEqual(v2.temporal(0, 10)[0, 3], 1.0)
        v2.observe(0, np.zeros((2, 10), np.float32)); v2.end_step()
        self.assertAlmostEqual(float(v2.temporal(0, 10)[0, 3]), 0.5)

    def test_sketch_channels_and_speculation(self):
        import torch
        from policies.apf_v2 import APFv2, APFv2Config
        D, N, g = 8, 64, 2
        kam = {1: np.tile(np.arange(D, dtype=np.float32), (2, 1))}   # pair (3, 7) largest
        v2 = APFv2(APFv2Config(sketch_channels=2), 2, 2, key_abs_mean=kam)
        self.assertEqual(sorted(v2.channels[1][0].tolist()), [3, 7])   # a whole RoPE pair
        keys = torch.zeros(2, N, D); keys[:, 40, 7] = 10.0                # needle in block 2
        q = torch.zeros(2 * g, D); q[:, 7] = 1.0
        mass = v2.speculate(1, q, keys, g, 1.0)
        self.assertEqual(mass.shape, (2, 4))
        self.assertTrue((mass.argmax(-1) == 2).all())
        self.assertAlmostEqual(v2.sketch_bytes_fraction(128), 2 / 256)


if __name__ == "__main__":
    unittest.main()
