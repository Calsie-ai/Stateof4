"""Tiny CPU-only information extraction; no LLM requests or model weights."""
import numpy as np
from stateof4 import TemporalGate, InformationExtractor, LLMAdapter

gate = TemporalGate(8, 4, persistence_ms=100)
extractor = InformationExtractor()
frame = np.zeros((8, 8, 3), dtype=np.uint8)
observations = [extractor.update(gate.update(frame, 0), 0)]
frame[:4,:4] = 255
observations.append(extractor.update(gate.update(frame, 33.33), 33.33))
context = LLMAdapter().prepare(observations, question="Which patches changed?")
print(context.text)
