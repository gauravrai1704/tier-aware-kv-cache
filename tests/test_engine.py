"""Tests for the multi-request engine (tierkv/engine.py, pool.py, link.py).

1. In exact mode every request gets exactly the tokens an ordinary cache gives it alone,
   whatever the T1 size, batch, prefix sharing or link policy.
2. With the run-time checks on, the correct protocol never reads a stale page, and the
   planted bugs that the TLA+ model says break safety are caught.
"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from test_tierkv import reference, tiny_model
    from tierkv.engine import EngineConfig, Request, serve
    from tierkv.pool import FREE, READY, RETIRING, Bugs, SlotPool
    from tierkv.runtime import register
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "transformers not available")
class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register()
        cls.model = tiny_model()
        g = torch.Generator().manual_seed(1)
        shared = torch.randint(0, 128, (1, 40), generator=g)
        cls.prompts = [torch.cat([shared, torch.randint(0, 128, (1, n), generator=g)], 1) for n in (5, 23, 0, 60)]
        cls.refs = [reference(cls.model, p, 15) for p in cls.prompts]

    def run_engine(self, **kw):
        reqs = [Request(i, p, 16, arrival=i) for i, p in enumerate(self.prompts)]
        cfg = dict(t1_pages=24, mode="exact", max_batch=4, check=True)
        cfg.update(kw)
        stats = serve(self.model, EngineConfig(**cfg), reqs)
        return [r.gen for r in reqs], stats

    def test_exact_matches_reference(self):
        for t1 in (10, 16, 64):
            for kw in ({}, {"prefix_sharing": False}, {"link_policy": "fifo"}, {"prefetch": False},
                       {"page": "block"}):
                gens, st = self.run_engine(t1_pages=t1 if kw.get("page") != "block" else max(t1 // 2, 5), **kw)
                self.assertEqual(gens, self.refs, f"t1={t1} {kw}")
                self.assertGreater(st["checks"], 0)

    def test_prefix_sharing_shares_blocks(self):
        _, on = self.run_engine(prefix_sharing=True)
        _, off = self.run_engine(prefix_sharing=False)
        self.assertEqual(on["shared_blocks"], 3 * 2)          # 40 shared tokens = 2 full blocks, 3 later requests
        self.assertEqual(off["shared_blocks"], 0)

    def test_sparse_full_budget_is_exact(self):
        for sel in ("apf_v2", "apf_v2v", "ema"):
            gens, _ = self.run_engine(mode="sparse", budget=1.0, selector=sel)
            self.assertEqual(gens, self.refs, sel)

    def test_sparse_runs_clean_under_pressure(self):
        for sel in ("apf_v2", "apf_v2v"):
            _, st = self.run_engine(mode="sparse", budget=0.3, selector=sel, t1_pages=12, cpu_link_GBps=0.02)
            self.assertGreater(st["checks"], 0)

    def test_planted_bugs_are_caught(self):
        """The bugs that break safety by themselves (model: BugPublishEarly, BugToctou, BugNoWait)."""
        for bug in ("publish_early", "toctou", "no_wait"):
            with self.assertRaisesRegex(AssertionError, "stale read", msg=bug):
                self.run_engine(t1_pages=16, bugs=Bugs(**{bug: True}), cpu_link_GBps=0.02)

    def test_correct_protocol_under_slow_link(self):
        gens, st = self.run_engine(t1_pages=16, cpu_link_GBps=0.02)
        self.assertEqual(gens, self.refs)
        self.assertGreater(st["evictions"], 0)


class TestPool(unittest.TestCase):
    def pool(self, n=4, **bugs):
        return SlotPool(0, n, (1, 2, 2), torch.float32, "cpu", Bugs(**bugs))

    def test_pinned_slot_is_never_evicted(self):
        p = self.pool(2)
        s0, f0 = p.reserve(10, set(), pin=False)
        p.complete(s0)
        s1, _ = p.reserve(11, set(), pin=False)
        p.complete(s1)
        [(s, _)] = p.lookup_pin([10])
        self.assertEqual(s, s0)
        s2, _ = p.reserve(12, set(), pin=False)               # must evict 11, not the pinned 10
        self.assertEqual(s2, s1)
        self.assertEqual(p.slot_of(10), s0)
        self.assertEqual(p.slot_of(11), -1)
        p.check_consistent()

    def test_all_pinned_means_no_slot(self):
        p = self.pool(1)
        s, _ = p.reserve(1, set(), pin=True)
        p.complete(s)
        self.assertEqual(p.reserve(2, set(), pin=False)[0], -1)

    def test_drop_while_loading_retires_after_copy(self):
        p = self.pool(2)
        s, f = p.reserve(5, set(), pin=False)
        p.drop(5)
        self.assertEqual(p.slot_of(5), -1)
        self.assertNotEqual(p.state[s], FREE)                # the copy may still write it
        p.complete(s)
        with p.lock:
            p._reap()
        self.assertEqual(p.state[s], FREE)
        p.check_consistent()

    def test_cancel_only_unpinned(self):
        p = self.pool(2)
        s, f = p.reserve(5, set(), pin=True)
        self.assertFalse(p.cancel(5, s, f))
        p.unpin([s])
        self.assertTrue(p.cancel(5, s, f))
        self.assertEqual(p.state[s], FREE)
        self.assertTrue(f.host.is_set())

    def test_eager_reuse_skips_grace(self):
        class Pending:                                        # a last-use event that has not completed
            def query(self):
                return False
        for eager, expect in ((False, RETIRING), (True, FREE)):
            p = self.pool(1, eager_reuse=eager)
            s, _ = p.reserve(1, set(), pin=True)
            p.complete(s)
            p.unpin([s], Pending())
            self.assertEqual(p.state[s], READY)
            p.reserve(2, set(), pin=False)                    # evicts page 1
            if eager:
                self.assertEqual(p.slot_of(2), s)             # reused while a reader may still run
            else:
                self.assertEqual(p.state[s], RETIRING)        # held back until the reader is done
                self.assertEqual(p.slot_of(2), -1)


if __name__ == "__main__":
    unittest.main()
