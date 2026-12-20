import unittest
from stateof4 import State, TemporalState, AND, OR, XOR, NOT

class TestTemporalState(unittest.TestCase):
    def test_transitions(self):
        for bit, pending, stable in [(0, State.ZERO_PENDING, State.ZERO), (1, State.ONE_PENDING, State.ONE)]:
            a = TemporalState(bit, 100)
            self.assertEqual(a.state, pending)
            self.assertEqual(a.advance(40).remaining_ms, 60)
            self.assertEqual(a.advance(100).state, stable)

    def test_dominant_inputs(self):
        for bit in (0, 1):
            p = TemporalState(bit, 100)
            self.assertEqual(AND(TemporalState(0), p), TemporalState(0))
            self.assertEqual(OR(TemporalState(1), p), TemporalState(1))
            self.assertEqual(NOT(p), TemporalState(1-bit, 100))

    def test_settled_binary(self):
        for a in (0, 1):
            for b in (0, 1):
                x, y = TemporalState(a), TemporalState(b)
                self.assertEqual(AND(x,y).target, a & b)
                self.assertEqual(OR(x,y).target, a | b)
                self.assertEqual(XOR(x,y).target, a ^ b)

    def test_bounds(self):
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                TemporalState(1, invalid)

if __name__ == "__main__":
    unittest.main()
