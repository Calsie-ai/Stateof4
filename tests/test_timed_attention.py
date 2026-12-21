import unittest
try:
    import torch
except ImportError:
    torch = None

from stateof4 import (AdaptiveAttentionPolicy, TemporalModeController,
                      TimedAdaptiveTemporalAttention, TemporalTensor)


class TestTemporalModeController(unittest.TestCase):
    def make(self, dwell=100):
        return TemporalModeController(enter_ms=dwell, exit_ms=dwell)

    def test_four_states_and_delayed_switch(self):
        c = self.make()
        a = c.update(256, 0, 0)
        self.assertEqual((a.state.state.value, a.policy), ("0", "conservative"))
        a = c.update(256, 240, 33)
        self.assertEqual((a.state.state.value, a.policy, a.state.remaining_ms), ("1-", "conservative", 100))
        a = c.update(256, 220, 33)
        self.assertEqual(a.state.remaining_ms, 67)
        a = c.update(256, 190, 67)  # stays high for the hysteresis band
        self.assertEqual((a.state.state.value, a.policy), ("1", "dense"))
        a = c.update(256, 0, 33)
        self.assertEqual((a.state.state.value, a.policy), ("0-", "dense"))
        a = c.update(256, 0, 100)
        self.assertEqual((a.state.state.value, a.policy), ("0", "conservative"))

    def test_brief_spikes_vs_binary_hysteresis(self):
        timed, binary = self.make(100), self.make(0)
        trace = [0, 240, 0, 240, 0, 240, 0]
        a = [timed.update(256, n, 33).policy for n in trace]
        b = [binary.update(256, n, 33).policy for n in trace]
        self.assertEqual(a, ["conservative"] * 7)
        self.assertEqual(b, ["conservative", "dense", "conservative", "dense",
                             "conservative", "dense", "conservative"])

    def test_validation_and_reset(self):
        with self.assertRaises(ValueError):
            self.make(-1)
        c = self.make()
        with self.assertRaises(ValueError):
            c.update(256, 8, float("nan"))
        c.update(256, 256, 33)
        c.reset()
        self.assertEqual(c.state.state.value, "0")


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestTimedAttention(unittest.TestCase):
    def test_safe_dispatch_and_dense_controller_survives_reset(self):
        torch.manual_seed(7)
        layer = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
        adaptive = TimedAdaptiveTemporalAttention(layer, policy=AdaptiveAttentionPolicy(
            min_selective_tokens=4), enter_ms=10, exit_ms=10)
        x = torch.randn(4, 8)
        for i, active in enumerate(([False]*4, [True]*4, [True]*4, [False]*4, [False]*4)):
            x = x.clone()
            x[torch.tensor(active)] += 1
            t = TemporalTensor(x, torch.zeros(4, dtype=torch.uint8),
                torch.zeros(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64),
                torch.tensor(active, dtype=torch.bool), (2,2))
            result = adaptive(t, 10 if i else 0)
            self.assertEqual(result.control_state, ["0", "1-", "1", "0-", "0"][i])
            with torch.no_grad():
                ref = layer(x[None], x[None], x[None], need_weights=False)[0][0]
            torch.testing.assert_close(result.features, ref)
        adaptive.reset()
        self.assertEqual(adaptive.controller.state.state.value, "0")
