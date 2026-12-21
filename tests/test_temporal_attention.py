import unittest

try:
    import torch
except ImportError:
    torch = None

from stateof4 import TemporalTensor, TemporalAttention


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestTemporalAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
        self.x = torch.randn(4, 8)

    def temporal(self, x, active):
        return TemporalTensor(
            x, torch.zeros(4, dtype=torch.uint8),
            torch.zeros(4, dtype=torch.float64),
            torch.zeros(4, dtype=torch.float64),
            torch.tensor(active, dtype=torch.bool), (2, 2))

    def dense(self, x):
        with torch.no_grad():
            y, _ = self.model(x.unsqueeze(0), x.unsqueeze(0), x.unsqueeze(0), need_weights=False)
        return y[0]

    def test_default_dense_parity_and_idle_reuse(self):
        layer = TemporalAttention(self.model)
        cold = layer(self.temporal(self.x, [False] * 4))
        self.assertTrue(cold.full_refresh)
        self.assertEqual((cold.query_rows, cold.kv_rows), (4, 4))
        torch.testing.assert_close(cold.features, self.dense(self.x))
        idle = layer(self.temporal(self.x, [False] * 4))
        self.assertEqual((idle.query_rows, idle.kv_rows), (0, 0))
        torch.testing.assert_close(idle.features, cold.features)
        changed = self.x.clone()
        changed[1] += 4
        out = layer(self.temporal(changed, [False, True, False, False]))
        self.assertEqual((out.query_rows, out.kv_rows), (4, 1))
        torch.testing.assert_close(out.features, self.dense(changed), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(cold.features, self.dense(self.x))

    def test_selective_queries_and_refresh(self):
        layer = TemporalAttention(self.model, selective_queries=True, max_reuse_steps=2)
        cold = layer(self.temporal(self.x, [True] * 4))
        changed = self.x.clone()
        changed[2] += 4
        out = layer(self.temporal(changed, [False, False, True, False]))
        self.assertEqual((out.query_rows, out.kv_rows, out.attention_pairs), (1, 1, 4))
        torch.testing.assert_close(out.features[2], self.dense(changed)[2], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out.features[[0, 1, 3]], cold.features[[0, 1, 3]])
        refreshed = layer(self.temporal(changed, [False] * 4))
        self.assertTrue(refreshed.full_refresh)
        self.assertEqual(refreshed.reused_output_rows, 0)
        torch.testing.assert_close(refreshed.features, self.dense(changed))

    def test_force_refresh_and_error_recovery(self):
        layer = TemporalAttention(self.model)
        layer(self.temporal(self.x, [True] * 4))
        forced = layer(self.temporal(self.x, [False] * 4), force_refresh=True)
        self.assertEqual(forced.query_rows, 4)
        self.model.train()
        with self.assertRaises(ValueError):
            layer(self.temporal(self.x, [False] * 4))
        self.model.eval()
        self.assertTrue(layer(self.temporal(self.x, [False] * 4)).full_refresh)

    def test_reject_unsupported_attention(self):
        with self.assertRaises(ValueError):
            TemporalAttention(torch.nn.MultiheadAttention(8, 2, add_zero_attn=True).eval())
        with self.assertRaises(ValueError):
            TemporalAttention(self.model, max_reuse_steps=0)


if __name__ == "__main__":
    unittest.main()
