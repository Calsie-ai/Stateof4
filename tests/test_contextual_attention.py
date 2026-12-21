import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None
from stateof4 import ContextualTemporalAttention, TemporalTensor


class TestContextRepairIdentity(unittest.TestCase):
    def test_shifted_softmax_repair(self):
        # Independent double-precision mathematical check, no PyTorch required.
        rng = np.random.default_rng(12)
        q, k, v = (rng.normal(size=(12, 4)) for _ in range(3))
        idx = [2, 7]
        k2, v2 = k.copy(), v.copy()
        k2[idx] += .5
        v2[idx] -= .7
        scores = q @ k.T / 2
        shift = scores.max(1, keepdims=True)
        w = np.exp(scores-shift)
        mass, num = w.sum(1, keepdims=True), w @ v
        new_logits = q @ k2[idx].T / 2
        shift2 = np.maximum(shift, new_logits.max(1, keepdims=True))
        factor = np.exp(shift-shift2)
        old_w = np.exp(scores[:, idx]-shift2)
        new_w = np.exp(new_logits-shift2)
        m2 = mass*factor-old_w.sum(1, keepdims=True)+new_w.sum(1, keepdims=True)
        n2 = num*factor-old_w@v[idx]+new_w@v2[idx]
        dense = q @ k2.T / 2
        dense_w = np.exp(dense-dense.max(1, keepdims=True))
        np.testing.assert_allclose(n2/m2, dense_w@v2/dense_w.sum(1, keepdims=True), rtol=1e-12, atol=1e-12)


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestContextualAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
        self.x = torch.randn(8, 8)

    def temporal(self, x, mask):
        return TemporalTensor(x, torch.zeros(8, dtype=torch.uint8),
            torch.zeros(8, dtype=torch.float64), torch.zeros(8, dtype=torch.float64),
            torch.tensor(mask, dtype=torch.bool), (2,4))

    def dense(self, x):
        with torch.no_grad():
            return self.model(x[None], x[None], x[None], need_weights=False)[0][0]

    def test_changed_key_repairs_unchanged_queries(self):
        layer = ContextualTemporalAttention(self.model, max_reuse_steps=8)
        cold = layer(self.temporal(self.x, [True]*8))
        self.assertEqual(cold.attention_pairs, 64)
        x = self.x.clone()
        x[1] += 2
        result = layer(self.temporal(x, [False, True]+[False]*6), 33.)
        self.assertEqual(result.repaired_rows, 7)
        self.assertEqual(result.attention_pairs, 22)
        self.assertEqual(result.query_rows, 1)
        torch.testing.assert_close(result.features, self.dense(x), rtol=1e-5, atol=1e-6)
        self.assertFalse(torch.equal(result.features[0], cold.features[0]))
        self.assertEqual(result.context_state_codes[0].item(), 3)
        idle = layer(self.temporal(x, [False]*8), 33.)
        self.assertEqual(idle.context_state_codes[0].item(), 2)
        self.assertEqual(idle.attention_pairs, 0)
        self.assertEqual(idle.output_rows, 0)
        torch.testing.assert_close(idle.features, self.dense(x))
        for i in (2, 3, 4):
            x = x.clone()
            x[i] -= 1
            result = layer(self.temporal(x, [j == i for j in range(8)]), 33.)
            torch.testing.assert_close(result.features, self.dense(x), rtol=1e-5, atol=1e-6)
        forced = layer(self.temporal(x, [False]*8), 0, force_refresh=True)
        self.assertTrue(forced.full_refresh)
        torch.testing.assert_close(forced.features, self.dense(x))

    def test_context_output_gate(self):
        layer = ContextualTemporalAttention(self.model, output_tolerance=10.)
        cold = layer(self.temporal(self.x, [True]*8))
        x = self.x.clone()
        x[0] += .1
        out = layer(self.temporal(x, [True]+[False]*7), 33.)
        self.assertEqual(out.output_rows, 1)
        torch.testing.assert_close(out.features[1:], cold.features[1:])
        forced = layer(self.temporal(x, [False]*8), 33., force_refresh=True)
        torch.testing.assert_close(forced.features, self.dense(x))

    def test_dense_fallback(self):
        layer = ContextualTemporalAttention(self.model)
        layer(self.temporal(self.x, [True]*8))
        x = self.x + 1
        out = layer(self.temporal(x, [True]*8), 33.)
        self.assertTrue(out.full_refresh)
        self.assertEqual(out.attention_pairs, 64)
        torch.testing.assert_close(out.features, self.dense(x))
