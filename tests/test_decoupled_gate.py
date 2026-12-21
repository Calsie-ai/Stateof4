import unittest
import numpy as np

from stateof4 import TemporalGate


class TestDecoupledGate(unittest.TestCase):
    def make(self, policy):
        return TemporalGate(4, 2, persistence_ms=100, max_reuse_ms=500,
                            refresh_policy=policy)

    def test_state_progress_without_refresh(self):
        coupled, decoupled = (self.make(p) for p in ("coupled", "decoupled"))
        f = np.zeros((4, 4, 3), dtype=np.uint8)
        for g in (coupled, decoupled):
            self.assertEqual(g.update(f, 0).active_tokens, 4)
        f[:2, :2] = 100
        for g in (coupled, decoupled):
            r = g.update(f, 33)
            self.assertEqual(r.states[0, 0], "1-")
            self.assertEqual(r.active_tokens, 1)
        # Small ongoing motion stays inside the cache-drift threshold.
        f[:2, :2] = 110
        a, b = coupled.update(f, 33), decoupled.update(f, 33)
        self.assertEqual(b.states[0, 0], "1-")
        self.assertEqual(b.remaining_ms[0, 0], 67)
        self.assertEqual((a.active_tokens, b.active_tokens), (1, 0))
        self.assertEqual(b.cache_age_ms[0, 0], 33)
        # Motion stops: current motion semantics switch to pending inactivity.
        a, b = coupled.update(f, 33), decoupled.update(f, 33)
        self.assertEqual(b.states[0, 0], "0-")
        self.assertEqual((a.active_tokens, b.active_tokens), (1, 0))
        a, b = coupled.update(f, 50), decoupled.update(f, 50)
        np.testing.assert_array_equal(a.states, b.states)
        np.testing.assert_array_equal(a.remaining_ms, b.remaining_ms)
        self.assertEqual(b.remaining_ms[0, 0], 50)
        self.assertEqual(b.active_tokens, 0)
        self.assertEqual(decoupled.update(f, 50).states[0, 0], "0")

    def test_reference_drift_and_expiry(self):
        gate = self.make("decoupled")
        f = np.zeros((4, 4), dtype=np.uint8)
        gate.update(f, 0)
        for value in (5, 10, 15):
            f[:2, :2] = value
            self.assertEqual(gate.update(f, 10).active_tokens, 0)
        f[:2, :2] = 20
        self.assertEqual(gate.update(f, 10).active_indices.tolist(), [0])
        self.assertEqual(gate.update(f, 460).active_tokens, 3)
        self.assertEqual(gate.update(f, 40).active_indices.tolist(), [0])
        self.assertEqual(gate.update(f, 0, force_refresh=True).active_tokens, 4)
        gate.reset()
        self.assertEqual(gate.update(f, 0).active_tokens, 4)

    def test_exact_any_pixel_and_unchanged_pending(self):
        gate = self.make("decoupled_exact")
        f = np.zeros((4, 4, 3), dtype=np.uint8)
        gate.update(f, 0)
        f[0, 0, 2] = 1
        self.assertEqual(gate.update(f, 10).active_indices.tolist(), [0])
        f[:2, :2] = 255
        self.assertEqual(gate.update(f, 10).states[0, 0], "1-")
        r = gate.update(f, 10)
        self.assertEqual(r.states[0, 0], "0-")
        self.assertEqual(r.active_tokens, 0)
        r = gate.update(f, 10)
        self.assertEqual(r.remaining_ms[0, 0], 90)
        self.assertEqual(r.active_tokens, 0)

    def test_default_unchanged_and_invalid_policy(self):
        self.assertEqual(TemporalGate(4, 2).refresh_policy, "coupled")
        with self.assertRaises(ValueError):
            self.make("unknown")
