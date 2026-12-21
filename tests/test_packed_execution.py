import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from stateof4 import (TemporalTensor, TemporalAttention, PackedTemporalAttention,
                     TorchTemporalGate, CompiledTorchTemporalGate)
from stateof4.compiled_gate import _step


@unittest.skipIf(torch is None, "optional CPU PyTorch not installed")
class TestPackedExecution(unittest.TestCase):
    def test_packed_parity(self):
        torch.manual_seed(1)
        for bias in (True, False):
            for selective in (False, True):
                model = torch.nn.MultiheadAttention(8, 2, bias=bias, batch_first=True).eval()
                a = TemporalAttention(model, selective_queries=selective, max_reuse_steps=4)
                b = PackedTemporalAttention(model, selective_queries=selective, max_reuse_steps=4)
                x = torch.randn(4, 8)
                for i, mask in enumerate(([True]*4, [False, True, False, True],
                                           [False]*4, [True]*4, [False]*4, [True]*4)):
                    x = x.clone()
                    x[torch.tensor(mask)] += .1
                    t = TemporalTensor(x, torch.zeros(4, dtype=torch.uint8),
                        torch.zeros(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64),
                        torch.tensor(mask), (2, 2))
                    old, new = a(t, force_refresh=i==5), b(t, force_refresh=i==5)
                    self.assertEqual((old.query_rows, old.kv_rows, old.full_refresh),
                                     (new.query_rows, new.kv_rows, new.full_refresh))
                    torch.testing.assert_close(old.features, new.features, rtol=1e-5, atol=1e-6)

    def test_gate_step_parity_without_compiler(self):
        # Test the graph's mathematical operations; never invoke a real compiler.
        with patch("stateof4.compiled_gate._compiled_step", return_value=_step):
            for policy in ("coupled", "decoupled", "decoupled_exact"):
                a = TorchTemporalGate(4, 2, refresh_policy=policy, max_reuse_ms=150)
                b = CompiledTorchTemporalGate(4, 2, refresh_policy=policy, max_reuse_ms=150)
                for channels in (False, True):
                    a.reset()
                    b.reset()
                    f = torch.zeros((4, 4, 3) if channels else (4, 4), dtype=torch.uint8)
                    for i, (value, dt) in enumerate(((0, 0), (100, 33), (110, 33),
                            (110, 33), (110, 250), (111, 33), (255, 0), (0, 33))):
                        f[:2, :2] = value
                        old = a.update(f, dt, force_refresh=i==6)
                        new = b.update(f, dt, force_refresh=i==6)
                        for name in ("active_mask", "state_codes", "remaining_ms", "cache_age_ms"):
                            torch.testing.assert_close(getattr(old, name), getattr(new, name), rtol=0, atol=0)
