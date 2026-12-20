import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None
from stateof4 import TemporalGate, TorchPatchEncoder


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestTorchAdapter(unittest.TestCase):
    def setUp(self):
        self.gate = TemporalGate(4, 2, persistence_ms=0)
        self.proj = torch.nn.Conv2d(3, 2, kernel_size=2, stride=2).eval()
        with torch.no_grad():
            self.proj.weight.fill_(0.25)
            self.proj.bias.zero_()
        self.adapter = TorchPatchEncoder.from_conv2d(self.proj, self.gate)
        self.frame = np.zeros((4, 4, 3), dtype=np.uint8)

    def dense(self):
        x = torch.from_numpy(self.frame.copy()).permute(2,0,1).unsqueeze(0).float() / 255
        with torch.no_grad():
            return self.proj(x).flatten(2).transpose(1,2)[0]

    def test_selected_rows_and_dense_parity(self):
        counts = []
        hook = self.proj.register_forward_pre_hook(lambda m, args: counts.append(args[0].shape[0]))
        try:
            first = self.adapter.encode(self.frame, 0)
            self.assertEqual(first.computed_tokens, 4)
            unchanged = self.adapter.encode(self.frame, 33)
            self.assertEqual(unchanged.computed_tokens, 0)
            self.frame[:2,:2] = 255
            changed = self.adapter.encode(self.frame, 33)
            self.assertEqual(changed.computed_tokens, 1)
            self.assertEqual(changed.reused_tokens, 3)
            self.assertEqual(counts, [4,1])
            torch.testing.assert_close(changed.features, self.dense())
            self.assertTrue(torch.equal(first.features, unchanged.features))
            self.assertEqual(first.features[0,0].item(), 0.0)
        finally:
            hook.remove()

    def test_force_and_error_recovery(self):
        self.adapter.encode(self.frame, 0)
        self.assertEqual(self.adapter.encode(self.frame, 0, force_refresh=True).computed_tokens, 4)
        self.adapter.encoder.train()
        with self.assertRaises(ValueError):
            self.adapter.encode(self.frame, 1)
        self.adapter.encoder.eval()
        self.assertEqual(self.adapter.encode(self.frame, 1).computed_tokens, 4)

    def test_invalid_projection(self):
        bad = torch.nn.Conv2d(3, 2, kernel_size=3, stride=1).eval()
        with self.assertRaises(ValueError):
            TorchPatchEncoder.from_conv2d(bad, self.gate)

if __name__ == "__main__":
    unittest.main()
