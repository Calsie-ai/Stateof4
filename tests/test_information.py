import json
import unittest
import numpy as np
from stateof4 import TemporalGate, InformationExtractor, LLMAdapter


class TestInformation(unittest.TestCase):
    def setUp(self):
        self.gate = TemporalGate(4, 2, persistence_ms=100, max_reuse_ms=500)
        self.extractor = InformationExtractor()
        self.frame = np.zeros((4, 4, 3), dtype=np.uint8)

    def observe(self, dt, timestamp, **kwargs):
        result = self.gate.update(self.frame, dt, **kwargs)
        return result, self.extractor.update(result, timestamp)

    def test_baseline_and_static(self):
        _, base = self.observe(0, 0)
        self.assertEqual(base.events[0].patch_runs, ((0, 4),))
        self.assertIsNone(base.events[0].previous_state)
        self.assertEqual(base.active_tokens, 4)
        _, static = self.observe(10, 10)
        self.assertEqual(static.events, ())
        self.assertEqual(static.reusable_tokens, 4)
        _, refresh = self.observe(0, 10, force_refresh=True)
        self.assertEqual(refresh.events, ())
        self.assertEqual(refresh.active_tokens, 4)

    def test_transition_and_exact_reconstruction(self):
        reconstructed = [None] * 4
        observations = []
        for i, (dt, time, value) in enumerate([
                (0, 0, 0), (10, 10, 60), (100, 110, 120),
                (10, 120, 120), (100, 220, 120)]):
            self.frame[:2, :2] = value
            result, obs = self.observe(dt, time)
            observations.append(obs)
            for event in obs.events:
                for start, end in event.patch_runs:
                    self.assertEqual(reconstructed[start:end], [event.previous_state] * (end-start))
                    reconstructed[start:end] = [event.state] * (end-start)
            self.assertEqual(reconstructed, result.states.ravel().tolist())
        self.assertEqual([o.events[0].state for o in observations], ["0", "1-", "1", "0-", "0"])
        self.assertEqual(observations[2].events[0].previous_duration_ms, 100)
        self.assertEqual(observations[1].events[0].remaining_ms, 100)

    def test_disjoint_runs(self):
        self.observe(0, 0)
        self.frame[:2, :2] = 255
        self.frame[2:, 2:] = 255
        _, obs = self.observe(10, 10)
        self.assertEqual(obs.events[0].patch_runs, ((0,1),(3,4)))
        self.assertEqual(obs.events[0].patch_count, 2)

    def test_invalid_timestamp_and_reset(self):
        result, _ = self.observe(0, 10)
        with self.assertRaises(ValueError):
            self.extractor.update(result, 9)
        with self.assertRaises(ValueError):
            self.extractor.update(result, float("nan"))
        self.extractor.reset()
        self.gate.reset()
        self.assertTrue(self.observe(0, 0)[1].is_baseline)

    def test_adapter_and_annotations(self):
        _, base = self.observe(0, 0)
        self.frame[:2,:2] = 255
        _, delta = self.observe(10, 10)
        adapter = LLMAdapter(token_counter=len)
        ctx = adapter.prepare([base,delta], question="What changed?", annotations={1:"External observation"})
        data = json.loads(ctx.text)
        self.assertEqual(data["schema"], "stateof4.temporal.v1")
        self.assertEqual(data["observations"][1]["events"][0]["to"], "1-")
        self.assertEqual(data["observations"][1]["external_annotation"], "External observation")
        self.assertEqual(ctx.observation_count, 2)
        self.assertEqual(ctx.event_count, 2)
        self.assertEqual(ctx.token_count, ctx.char_count)
        self.assertEqual(ctx.to_messages()[1]["content"], ctx.text)
        self.assertEqual(adapter.prepare([base,delta], max_tokens=10000).observation_count, 2)

    def test_budget_and_stream_guards(self):
        _, base = self.observe(0, 0)
        _, delta = self.observe(1, 1)
        for frames in ([], [delta], [base,base]):
            with self.assertRaises(ValueError):
                LLMAdapter().prepare(frames)
        with self.assertRaises(ValueError):
            LLMAdapter().prepare([base], max_chars=1)
        with self.assertRaises(ValueError):
            LLMAdapter().prepare([base], max_tokens=10)
        with self.assertRaises(ValueError):
            LLMAdapter(len).prepare([base], max_tokens=1)
        with self.assertRaises(ValueError):
            LLMAdapter().prepare([base], annotations={1:"missing"})
