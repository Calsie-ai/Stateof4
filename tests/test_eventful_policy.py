import unittest

try:
    import torch
except ImportError:
    torch = None

from stateof4 import FourStateTokenPolicy, SharedFourStateTokenPolicy


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestFourStateTokenPolicy(unittest.TestCase):
    def test_transitions_and_selection(self):
        p = FourStateTokenPolicy(1., persistence_ms=50.)
        x = torch.zeros(1, 2, 2)
        p.observe(x, 0)
        self.assertEqual(p.state_codes.tolist(), [[0, 0]])
        x[0, 0, 0] = 2
        p.observe(x, 20)
        self.assertEqual(p.state_codes.tolist(), [[3, 0]])
        self.assertEqual(p.select(torch.tensor([[[.9, 0.], [1.4, 0.]]])).tolist(), [[0]])
        x[0, 0, 0] = 4
        p.observe(x, 50)
        self.assertEqual(p.state_codes.tolist(), [[1, 0]])
        p.observe(x, 20)
        self.assertEqual(p.state_codes.tolist(), [[2, 0]])
        p.observe(x, 50)
        self.assertEqual(p.state_codes.tolist(), [[0, 0]])
        p.reset()
        self.assertIsNone(p.previous)

    def test_equal_threshold_and_snapshot(self):
        p = FourStateTokenPolicy(.5, multipliers=(1.,)*4)
        x = torch.zeros(1, 3, 2)
        p.observe(x, 0)
        x[0, 1, 0] = 2
        p.observe(x, 33)
        self.assertEqual(p.state_codes.tolist(), [[0, 3, 0]])
        error = torch.tensor([[[.6, 0.], [.5, 0.], [0., 0.]]])
        self.assertEqual(p.select(error).tolist(), [[0]])
        self.assertEqual(p.select(torch.zeros_like(error)).numel(), 0)
        with self.assertRaises(ValueError):
            p.observe(x, -1.)

    def test_shared_controller_local_error(self):
        shared = SharedFourStateTokenPolicy(1.)
        x = torch.zeros(1, 2, 2)
        shared.observe(x, 0.)
        x[0, 0, 0] = 2
        shared.observe(x, 10.)
        self.assertEqual(shared.state_codes.tolist(), [[3, 0]])
        self.assertEqual(shared.select(torch.tensor([[[.8, 0.], [1., 0.]]])).tolist(), [[0]])
        self.assertEqual(shared.select(torch.tensor([[[.1, 0.], [2., 0.]]])).tolist(), [[1]])
        # Selection by several layers does not advance time or mutate states.
        self.assertEqual(shared.remaining_ms.tolist(), [[250., 0.]])
        shared.reset()
        self.assertIsNone(shared.row_thresholds)

    def test_shared_equal_matches_uniform_reference(self):
        p = SharedFourStateTokenPolicy(.5, multipliers=(1.,)*4)
        x = torch.zeros(1, 3, 2)
        p.observe(x, 0)
        x[0, 1, 0] = 2
        p.observe(x, 33)
        error = torch.tensor([[[.6, 0.], [.5, 0.], [0., 0.]]])
        self.assertEqual(p.select(error).tolist(), [[0]])
        self.assertEqual(p.select(torch.zeros_like(error)).numel(), 0)
