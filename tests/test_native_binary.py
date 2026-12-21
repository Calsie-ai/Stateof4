import unittest

try:
    import torch
except ImportError:
    torch = None

from stateof4 import TorchTemporalGate, TorchNativePatchEncoder, TemporalAttention
from stateof4.torch_native import TorchBinaryReferenceGate


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestNativeBinary(unittest.TestCase):
    def test_matched_pipelines(self):
        for policy in ("decoupled", "decoupled_exact"):
            with self.subTest(policy=policy):
                torch.manual_seed(21)
                settings = dict(resolution=4, patch_size=2, persistence_ms=100,
                                max_reuse_ms=180, refresh_policy=policy, device="cpu")
                four = TorchTemporalGate(**settings)
                binary = TorchBinaryReferenceGate(**settings)
                projection = torch.nn.Conv2d(3, 8, 2, stride=2).eval()
                mha = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
                encoders = [TorchNativePatchEncoder.from_conv2d(projection, g) for g in (four, binary)]
                layers = [TemporalAttention(mha) for _ in encoders]
                f = torch.zeros(4, 4, 3, dtype=torch.uint8)
                for i, value in enumerate((0, 100, 110, 110, 120, 120, 120, 0)):
                    f[:2, :2] = value
                    if i >= 4:
                        f[3, 3, 1] = 1
                    dt = 0 if i == 0 else 33
                    a, b = [e.encode(f, dt, force_refresh=i == 7) for e in encoders]
                    self.assertTrue(torch.equal(a.active_mask, b.active_mask))
                    torch.testing.assert_close(a.features, b.features)
                    self.assertTrue(torch.equal(a.cache_age_ms, b.cache_age_ms))
                    self.assertEqual(b.state_codes.sum().item(), 0)
                    self.assertEqual(b.remaining_ms.sum().item(), 0)
                    if i == 1:
                        self.assertEqual(a.state_codes[0].item(), 3)
                        self.assertEqual(a.remaining_ms[0].item(), 100)
                    out_a, out_b = layers[0](a), layers[1](b)
                    self.assertEqual(out_a.query_rows, out_b.query_rows)
                    self.assertEqual(out_a.kv_rows, out_b.kv_rows)
                    torch.testing.assert_close(out_a.features, out_b.features)
                for e in encoders:
                    e.reset()
                self.assertEqual(encoders[1].encode(f, 0).active_mask.sum().item(), 4)

    def test_reject_unmatched_policy(self):
        with self.assertRaises(ValueError):
            TorchBinaryReferenceGate(4, 2, refresh_policy="coupled")
