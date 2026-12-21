import unittest

try:
    import torch
except ImportError:
    torch = None

from stateof4 import AdaptiveAttentionPolicy, AdaptiveTemporalAttention, TemporalTensor


class TestAdaptivePolicy(unittest.TestCase):
    def test_dispatch_and_opt_in(self):
        safe = AdaptiveAttentionPolicy()
        fast = AdaptiveAttentionPolicy(allow_approximate=True)
        self.assertEqual(safe.choose(256, 20), "conservative")
        self.assertEqual(fast.choose(256, 20), "selective")
        self.assertEqual(fast.choose(256, 128), "selective")
        self.assertEqual(fast.choose(256, 160), "conservative")
        self.assertEqual(fast.choose(256, 192), "dense")
        self.assertEqual(fast.choose(64, 5), "dense")
        self.assertEqual(fast.choose(64, 0), "conservative")

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            AdaptiveAttentionPolicy(selective_fraction=.9)
        with self.assertRaises(ValueError):
            AdaptiveAttentionPolicy(min_selective_tokens=0)
        with self.assertRaises(ValueError):
            AdaptiveAttentionPolicy().choose(4, 5)


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestAdaptiveAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
        self.x = torch.randn(4, 8)
        self.policy = AdaptiveAttentionPolicy(allow_approximate=True, min_selective_tokens=4)

    def temporal(self, x, active):
        return TemporalTensor(x, torch.zeros(4, dtype=torch.uint8),
                              torch.zeros(4, dtype=torch.float64),
                              torch.zeros(4, dtype=torch.float64),
                              torch.tensor(active, dtype=torch.bool), (2, 2))

    def dense(self, x):
        with torch.no_grad():
            return self.model(x[None], x[None], x[None], need_weights=False)[0][0]

    def test_switching_and_refresh(self):
        layer = AdaptiveTemporalAttention(self.model, policy=self.policy)
        dense = layer(self.temporal(self.x, [True]*4))
        self.assertEqual(dense.policy, "dense")
        self.assertEqual(dense.query_rows, 4)
        torch.testing.assert_close(dense.features, self.dense(self.x))
        # Rebuild after dense, then test genuine partial compute.
        warm = layer(self.temporal(self.x, [False]*4))
        self.assertTrue(warm.full_refresh)
        changed = self.x.clone()
        changed[0] += 3
        partial = layer(self.temporal(changed, [True, False, False, False]))
        self.assertEqual(partial.policy, "selective")
        self.assertEqual((partial.query_rows, partial.kv_rows), (1, 1))
        torch.testing.assert_close(partial.features[0], self.dense(changed)[0])
        restored = layer(self.temporal(changed, [False]*4))
        self.assertEqual(restored.policy, "conservative")
        self.assertTrue(restored.full_refresh)
        torch.testing.assert_close(restored.features, self.dense(changed))
        idle = layer(self.temporal(changed, [False]*4))
        self.assertEqual(idle.query_rows, 0)
        torch.testing.assert_close(idle.features, self.dense(changed))

    def test_safe_mode_and_dense_fallback(self):
        layer = AdaptiveTemporalAttention(self.model,
            policy=AdaptiveAttentionPolicy(min_selective_tokens=4))
        layer(self.temporal(self.x, [False]*4))
        changed = self.x.clone()
        changed[0] += 2
        out = layer(self.temporal(changed, [True, False, False, False]))
        self.assertEqual(out.policy, "conservative")
        torch.testing.assert_close(out.features, self.dense(changed))
        changed += 1
        dense = layer(self.temporal(changed, [True]*4))
        self.assertEqual(dense.policy, "dense")
        torch.testing.assert_close(dense.features, self.dense(changed))
        self.assertIsNone(layer._keys)
        reentered = layer(self.temporal(changed, [False]*4))
        self.assertTrue(reentered.full_refresh)
        torch.testing.assert_close(reentered.features, self.dense(changed))

    def test_invalid_input_resets(self):
        layer = AdaptiveTemporalAttention(self.model, policy=self.policy)
        layer(self.temporal(self.x, [False]*4))
        self.model.train()
        with self.assertRaises(ValueError):
            layer(self.temporal(self.x, [True]*4))
        self.model.eval()
        self.assertTrue(layer(self.temporal(self.x, [False]*4)).full_refresh)
