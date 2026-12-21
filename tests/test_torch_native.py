import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None

from stateof4 import (TemporalGate, TorchTemporalGate, TorchNativePatchEncoder,
                     TemporalTensor, TemporalAttention)


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestTorchNative(unittest.TestCase):
    def test_gate_parity_all_policies(self):
        for policy in ("coupled", "decoupled", "decoupled_exact"):
            with self.subTest(policy=policy):
                options = dict(resolution=(4, 6), patch_size=2, persistence_ms=100,
                               max_reuse_ms=160, refresh_policy=policy)
                cpu = TemporalGate(**options)
                native = TorchTemporalGate(**options, device="cpu")
                f = np.zeros((4, 6, 3), dtype=np.uint8)
                for i, (value, dt) in enumerate(((0, 0), (100, 33), (110, 33),
                         (110, 33), (110, 50), (120, 33), (120, 160), (0, 33))):
                    f[:2, :2] = value
                    if i >= 3:
                        f[3, 5, 1] = 1
                    force = i == 7
                    a = cpu.update(f, dt, force_refresh=force)
                    b = native.update(torch.from_numpy(f), dt, force_refresh=force)
                    np.testing.assert_array_equal(a.active_mask, b.active_mask.numpy())
                    np.testing.assert_array_equal(a.states, np.array(TemporalTensor.STATE_CODES)[b.state_codes.numpy()])
                    np.testing.assert_allclose(a.remaining_ms, b.remaining_ms.numpy())
                    np.testing.assert_allclose(a.cache_age_ms, b.cache_age_ms.numpy())

    def test_native_features_and_attention(self):
        torch.manual_seed(13)
        gate = TorchTemporalGate(4, 2, refresh_policy="decoupled_exact", device="cpu")
        projection = torch.nn.Conv2d(3, 8, 2, stride=2).eval()
        encoder = TorchNativePatchEncoder.from_conv2d(projection, gate)
        mha = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
        attention = TemporalAttention(mha)
        frame = torch.zeros(4, 4, 3, dtype=torch.uint8)
        initial = encoder.encode(frame, 0)
        self.assertEqual(encoder.last_computed_tokens, 4)
        attention(initial)
        frame[0, 0, 0] = 1
        updated = encoder.encode(frame, 33)
        self.assertEqual(encoder.last_computed_tokens, 1)
        with torch.no_grad():
            x = projection(frame.permute(2, 0, 1)[None].float()/255).flatten(2).transpose(1,2)
            expected = mha(x, x, x, need_weights=False)[0][0]
        torch.testing.assert_close(updated.features, x[0])
        torch.testing.assert_close(attention(updated).features, expected)
        idle = encoder.encode(frame, 33)
        self.assertEqual(encoder.last_computed_tokens, 0)
        torch.testing.assert_close(idle.features, updated.features)
        self.assertTrue(torch.equal(initial.state_codes, torch.zeros(4, dtype=torch.uint8)))
        self.assertFalse(torch.equal(initial.features, updated.features))

    def test_grayscale_and_snapshot(self):
        gate = TorchTemporalGate(4, 2, refresh_policy="decoupled_exact")
        f = torch.zeros(4, 4, dtype=torch.uint8)
        first = gate.update(f, 0)
        f[:2, :2] = 255
        second = gate.update(f, 33)
        self.assertEqual(second.state_codes[0, 0].item(), 3)
        self.assertEqual(second.active_tokens, 1)
        third = gate.update(f, 33)
        self.assertEqual(third.state_codes[0, 0].item(), 2)
        self.assertEqual(third.active_tokens, 0)
        self.assertEqual(first.remaining_ms.sum().item(), 0)
        self.assertEqual(second.remaining_ms[0, 0].item(), 250)
        with self.assertRaises(ValueError):
            gate.update(f.float(), 33)
