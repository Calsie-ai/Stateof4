import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None

from stateof4 import EncodedFrame, GateResult, TemporalGate, TorchPatchEncoder, TensorAdapter


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestTensorAdapter(unittest.TestCase):
    def test_all_four_states_and_order(self):
        gate = GateResult(
            np.array([[True, False], [True, False]]),
            np.array([["0", "1"], ["0-", "1-"]]),
            np.array([[0., 0.], [50., 250.]]),
            np.array([[0., 33.], [0., 66.]])
        )
        features = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        result = TensorAdapter.prepare(EncodedFrame(features, gate))
        self.assertIs(result.features, features)
        self.assertEqual(result.grid_shape, (2, 2))
        self.assertEqual(result.state_codes.tolist(), [0, 1, 2, 3])
        self.assertEqual(result.state_codes.dtype, torch.uint8)
        self.assertEqual(result.remaining_ms.tolist(), [0., 0., 50., 250.])
        self.assertEqual(result.cache_age_ms.tolist(), [0., 33., 0., 66.])
        self.assertEqual(result.active_mask.dtype, torch.bool)
        indices, rows = result.active_rows()
        self.assertEqual(indices.tolist(), [0, 2])
        torch.testing.assert_close(rows, features[[0, 2]])
        combined = result.augmented()
        self.assertEqual(tuple(combined.shape), (4, 10))
        torch.testing.assert_close(combined[:, :3], features)
        torch.testing.assert_close(combined[:, 3:7], torch.eye(4))
        torch.testing.assert_close(combined[:, 7], torch.tensor([0., 0., .05, .25]))
        torch.testing.assert_close(combined[:, 8], torch.tensor([0., .033, 0., .066]))
        torch.testing.assert_close(combined[:, 9], torch.tensor([1., 0., 1., 0.]))
        # A custom compatible AI layer can consume the combined tensor.
        model = torch.nn.Linear(10, 2).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(combined.unsqueeze(0)).shape), (1, 4, 2))

    def test_encoder_integration(self):
        gate = TemporalGate(4, 2)
        projection = torch.nn.Conv2d(3, 3, 2, stride=2).eval()
        encoder = TorchPatchEncoder.from_conv2d(projection, gate)
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        first = TensorAdapter.prepare(encoder.encode(frame, 0))
        self.assertEqual(first.active_mask.tolist(), [True] * 4)
        second = TensorAdapter.prepare(encoder.encode(frame, 33))
        self.assertEqual(tuple(second.active_rows()[1].shape), (0, 3))
        frame[:2, :2] = 255
        third = TensorAdapter.prepare(encoder.encode(frame, 33))
        self.assertEqual(third.state_codes.tolist(), [3, 0, 0, 0])
        self.assertEqual(third.active_mask.tolist(), [True, False, False, False])
        self.assertEqual(third.remaining_ms.tolist(), [250., 0., 0., 0.])
        self.assertEqual(first.state_codes.tolist(), [0] * 4)

    def test_invalid_metadata(self):
        gate = GateResult(np.ones((1, 1), bool), np.array([["bad"]]),
                          np.zeros((1, 1)), np.zeros((1, 1)))
        with self.assertRaises(ValueError):
            TensorAdapter.prepare(EncodedFrame(torch.zeros(1, 3), gate))
        with self.assertRaises(ValueError):
            TensorAdapter.prepare(EncodedFrame(torch.zeros(2, 3), gate))
