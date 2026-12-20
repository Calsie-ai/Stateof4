"""Tiny illustration of caching independent patch features (no model download)."""
import numpy as np
from stateof4 import TemporalGate

gate = TemporalGate(resolution=8, patch_size=4, persistence_ms=100)
cache = np.empty((4, 3), dtype=np.float32)
frame = np.zeros((8, 8, 3), dtype=np.uint8)

for index in range(4):
    if index == 2:
        frame[:4, :4] = 255
    result = gate.update(frame, 33.33)
    # Only selected patch-local features are actually computed.
    for i in result.active_indices:
        y, x = divmod(int(i), 2)
        cache[i] = frame[y*4:(y+1)*4, x*4:(x+1)*4].mean(axis=(0,1))
    print(index, result.active_tokens, result.reusable_tokens, result.pruning_ratio)
