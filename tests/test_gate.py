import unittest
import numpy as np
from stateof4 import TemporalGate

class TestGate(unittest.TestCase):
    def setUp(self):
        self.gate = TemporalGate(resolution=4, patch_size=2, persistence_ms=100, max_reuse_ms=500)
        self.frame = np.zeros((4, 4, 3), dtype=np.uint8)

    def test_first_and_static(self):
        self.assertEqual(self.gate.update(self.frame, 0).active_tokens, 4)
        r = self.gate.update(self.frame, 33)
        self.assertEqual(r.reusable_tokens, 4)
        self.assertEqual(r.pruning_ratio, 1.0)
        self.assertFalse(r.active_mask.flags.writeable)

    def test_change_and_decay(self):
        self.gate.update(self.frame, 0)
        self.frame[:2, :2] = 255
        r = self.gate.update(self.frame, 33)
        self.assertEqual(r.active_indices.tolist(), [0])
        self.assertEqual(r.states[0, 0], "1-")
        r = self.gate.update(self.frame, 33)
        self.assertEqual(r.states[0, 0], "0-")
        self.assertEqual(r.active_tokens, 1)
        r = self.gate.update(self.frame, 100)
        self.assertEqual(r.states[0, 0], "0")
        self.assertEqual(r.active_tokens, 0)

    def test_motion_settles_one_then_offset(self):
        self.gate.update(self.frame, 0)
        self.frame[:2, :2] = 60
        self.assertEqual(self.gate.update(self.frame, 1).states[0,0], "1-")
        self.frame[:2, :2] = 120
        self.assertEqual(self.gate.update(self.frame, 100).states[0,0], "1")
        self.assertEqual(self.gate.update(self.frame, 1).states[0,0], "0-")

    def test_accumulated_drift(self):
        self.gate.update(self.frame, 0)
        for value in (5, 10, 15):
            self.frame[:2,:2] = value
            self.assertEqual(self.gate.update(self.frame, 10).active_tokens, 0)
        self.frame[:2,:2] = 20
        self.assertEqual(self.gate.update(self.frame, 10).active_indices.tolist(), [0])

    def test_refresh_and_reset(self):
        self.gate.update(self.frame, 0)
        self.assertEqual(self.gate.update(self.frame, 499).active_tokens, 0)
        self.assertEqual(self.gate.update(self.frame, 1).active_tokens, 4)
        self.assertEqual(self.gate.update(self.frame, 0, force_refresh=True).active_tokens, 4)
        self.gate.reset()
        self.assertEqual(self.gate.update(self.frame, 0).active_tokens, 4)

    def test_rectangular_grayscale(self):
        gate = TemporalGate((4,6), 2)
        f = np.zeros((4,6), dtype=np.uint8)
        self.assertEqual(gate.update(f, 0).active_mask.shape, (2,3))
        f[2:,4:] = 255
        self.assertEqual(gate.update(f, 1).active_indices.tolist(), [5])

    def test_bad_inputs(self):
        for invalid in (-1, float("nan")):
            with self.assertRaises(ValueError):
                self.gate.update(self.frame, invalid)
        with self.assertRaises(ValueError):
            self.gate.update(self.frame.astype(float), 1)
        with self.assertRaises(ValueError):
            TemporalGate(resolution=5, patch_size=2)

if __name__ == "__main__":
    unittest.main()
