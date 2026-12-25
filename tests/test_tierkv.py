"""Tests for the tiered KV runtime (tierkv/) on a tiny randomly initialised model.

The key invariant: in ``exact`` mode the tiered cache must produce exactly the
tokens an ordinary cache produces, whatever the T1 size and residency policy.
"""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from tierkv.runtime import TierConfig, generate_tiered, register
    from tierkv.residency import PAC, LRU
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      attn_implementation="tierkv")
    m = Qwen2ForCausalLM(cfg).eval()
    m.config.eos_token_id = -1
    return m


def reference(model, ids, n):
    with torch.no_grad():
        model.config._attn_implementation = "sdpa"
        out = model(input_ids=ids, use_cache=True)
        cache = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        gen = [nxt.item()]
        for _ in range(n):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            gen.append(nxt.item())
        model.config._attn_implementation = "tierkv"
    return gen


@unittest.skipUnless(HAVE, "transformers not available")
class TestTieredRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register()
        cls.model = tiny_model()
        g = torch.Generator().manual_seed(1)
        cls.ids = torch.randint(0, 128, (1, 150), generator=g)    # 150 tokens: partial last block
        cls.ref = reference(cls.model, cls.ids, 20)

    def test_exact_mode_is_lossless_for_every_policy_and_size(self):
        for page in ["head", "block"]:
            for res in ["lru", "aol", "pac", "apf"]:
                for t1 in [2, 4, 64]:
                    with self.subTest(page=page, res=res, t1=t1):
                        gen, st, _ = generate_tiered(self.model, self.ids, TierConfig(
                            t1_blocks=t1, residency=res, page=page, t1_device="cpu"), 20)
                        self.assertEqual(gen, self.ref)

    def test_exact_mode_counters(self):
        _, st, _ = generate_tiered(self.model, self.ids, TierConfig(t1_blocks=64, t1_device="cpu"), 20)
        self.assertEqual(st["hit_rate"], 1.0)                 # everything fits
        self.assertEqual(st["misses_per_token"], 0.0)
        _, st, _ = generate_tiered(self.model, self.ids, TierConfig(t1_blocks=3, t1_device="cpu"), 20)
        self.assertLess(st["hit_rate"], 0.5)
        self.assertGreater(st["h2d_MB_per_token"], 0.0)

    def test_sparse_full_budget_equals_dense(self):
        for page in ["head", "block"]:
            gen, _, _ = generate_tiered(self.model, self.ids, TierConfig(t1_blocks=64, mode="sparse", budget=1.0,
                                                                         selector="apf_v2", page=page,
                                                                         t1_device="cpu"), 20)
            self.assertEqual(gen, self.ref)

    def test_paging_does_not_change_sparse_output(self):
        """Paging granularity is a data-plane choice: same selection, same tokens, fewer bytes."""
        out = {}
        for page in ["head", "block"]:
            out[page] = generate_tiered(self.model, self.ids, TierConfig(t1_blocks=4, mode="sparse", budget=0.2,
                                                                         page=page, t1_device="cpu"), 15)
        self.assertEqual(out["head"][0], out["block"][0])
        self.assertLessEqual(out["head"][1]["h2d_MB_per_token"], out["block"][1]["h2d_MB_per_token"])

    def test_sparse_reads_fewer_blocks(self):
        _, dense, _ = generate_tiered(self.model, self.ids, TierConfig(t1_blocks=4, t1_device="cpu"), 10)
        for sel in ["apf_v2", "ema", "oracle"]:
            _, st, _ = generate_tiered(self.model, self.ids, TierConfig(t1_blocks=4, mode="sparse", budget=0.2,
                                                                        selector=sel, t1_device="cpu"), 10)
            self.assertLess(st["pages_read_per_token"], dense["pages_read_per_token"])

    def test_tiny_t1_still_runs(self):
        for res in ["lru", "apf"]:
            gen, _, _ = generate_tiered(self.model, self.ids, TierConfig(t1_blocks=2, mode="sparse", budget=0.3,
                                                                         residency=res, t1_device="cpu"), 10)
            self.assertEqual(len(gen), 11)


@unittest.skipUnless(HAVE, "transformers not available")
class TestResidency(unittest.TestCase):
    def test_pac_attributes_cost_by_attention_share(self):
        p = PAC(1)
        p.observe(0, np.array([3, 5, 7]), np.array([0.6, 0.3, 0.1]), np.array([True, True, False]), 90.0)
        self.assertAlmostEqual(p.pac[0][3], 60.0)
        self.assertAlmostEqual(p.pac[0][5], 30.0)
        self.assertEqual(p.pac[0].get(7, 0.0), 0.0)            # T1 hit: no slow-tier cost

    def test_lru_victim(self):
        r = LRU(1)
        r.observe(0, np.array([1, 2]), np.ones(2), np.zeros(2, bool), 0)
        r.end_step()
        r.observe(0, np.array([2]), np.ones(1), np.zeros(1, bool), 0)
        self.assertEqual(r.victim(0, [1, 2], set()), 1)
        self.assertEqual(r.victim(0, [1, 2], {1}), 2)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE, "transformers not available")
class TestBenchConfig(unittest.TestCase):
    def test_equal_memory_padding(self):
        from tierkv.bench import config_meta_fraction, parse_config
        # D = 128, r = 32: APF sketch = 12.5% of KV; Quest digests = 1/16 = 6.25%
        fa = config_meta_fraction("sparse:apf_v2:apf:0.06", 128, 8, 16, 32)
        fq = config_meta_fraction("sparse:quest:lru:0.06", 128, 8, 16, 32)
        fe = config_meta_fraction("sparse:ema:lru:0.06", 128, 8, 16, 32)
        self.assertAlmostEqual(fa, 0.125)
        self.assertAlmostEqual(fq, 0.0625)
        self.assertEqual(fe, 0.0)
        fmax = max(fa, fq, fe)
        self.assertEqual(parse_config("sparse:apf_v2:apf:0.06", 1000, 0.05, 32, 16, fmax - fa).t1_blocks, 60)
        self.assertEqual(parse_config("sparse:quest:lru:0.06", 1000, 0.05, 32, 16, fmax - fq).t1_blocks, 60 + 63)
        self.assertEqual(parse_config("sparse:ema:lru:0.06", 1000, 0.05, 32, 16, fmax - fe).t1_blocks, 60 + 125)
        c = parse_config("sparse:ema:lru:0.06:block", 1000, 0.05, 32, 16)
        self.assertEqual((c.t1_blocks, c.page), (60, "block"))


@unittest.skipUnless(HAVE, "transformers not available")
class TestBaselines(unittest.TestCase):
    """Published selectors on the shared data plane."""

    @classmethod
    def setUpClass(cls):
        register()
        cls.model = tiny_model()
        g = torch.Generator().manual_seed(2)
        cls.ids = torch.randint(0, 128, (1, 150), generator=g)
        cls.ref = reference(cls.model, cls.ids, 12)

    def run_cfg(self, sel, budget, n=12, **kw):
        return generate_tiered(self.model, self.ids, TierConfig(t1_blocks=4, mode="sparse", budget=budget,
                                                                selector=sel, t1_device="cpu", **kw), n)

    def test_full_budget_is_lossless(self):
        for sel in ["quest", "arkvale", "infinigen", "apf_v2v"]:
            with self.subTest(sel=sel):
                self.assertEqual(self.run_cfg(sel, 1.0)[0], self.ref)

    def test_shadowkv_full_rank_matches_dense(self):
        from tierkv import baselines
        old = baselines.ShadowKV.__init__.__defaults__
        baselines.ShadowKV.__init__.__defaults__ = (1.0,) + old[1:]           # rank ratio 1: exact keys
        try:
            gen, st, _ = self.run_cfg("shadowkv", 1.0)
        finally:
            baselines.ShadowKV.__init__.__defaults__ = old
        self.assertEqual(gen, self.ref)

    def test_shadowkv_moves_values_only(self):
        _, sk, _ = self.run_cfg("shadowkv", 0.3)
        _, qu, _ = self.run_cfg("quest", 0.3)
        self.assertGreater(sk["misses_per_token"], 0)
        per_miss_sk = sk["stall_MB_per_token"] / sk["misses_per_token"]
        per_miss_q = qu["stall_MB_per_token"] / qu["misses_per_token"]
        self.assertAlmostEqual(per_miss_sk, per_miss_q / 2, places=6)

    def test_demand_vs_predictive(self):
        _, q, _ = self.run_cfg("quest", 0.3)
        _, ig, _ = self.run_cfg("infinigen", 0.3)
        self.assertEqual(q["prefetch_issued"], 0)                 # needs the real query: no prefetch possible
        self.assertGreater(ig["prefetch_issued"], 0)              # speculated one layer early
        _, v, _ = self.run_cfg("apf_v2v", 0.3)
        self.assertGreater(v["prefetch_issued"], 0)               # predict-then-verify still prefetches

    def test_quest_bound_is_an_upper_bound(self):
        from tierkv.baselines import Quest
        torch.manual_seed(0)

        class RT:  # minimal runtime stub
            L, n_kv, d, g, dtype, max_blocks = 1, 2, 8, 2, torch.float32, 4

            class cfg:
                block_size, t1_device = 4, "cpu"
        qs = Quest(RT())
        k = torch.randn(2, 14, 8)
        qs.prefill(0, None, k, None)
        q = torch.randn(4, 8)
        mn, mx = qs.kmin[0][:, :4], qs.kmax[0][:, :4]
        ub = torch.maximum(q.view(2, 2, 1, 8) * mn[:, None], q.view(2, 2, 1, 8) * mx[:, None]).sum(-1)
        true = torch.einsum("hgd,hnd->hgn", q.view(2, 2, 8), k)
        for b in range(4):
            blk = true[:, :, b * 4:min(14, (b + 1) * 4)].amax(-1)
            self.assertTrue(bool((ub[:, :, b] >= blk - 1e-5).all()))


if __name__ == "__main__":
    unittest.main()
