"""Minimal CPU-only patch projection demo; no model weights are downloaded."""
import numpy as np
import torch
from stateof4 import TemporalGate, TorchPatchEncoder

projection = torch.nn.Conv2d(3, 16, kernel_size=14, stride=14).eval()
adapter = TorchPatchEncoder.from_conv2d(projection, TemporalGate())
frame = np.zeros((518, 518, 3), dtype=np.uint8)
for i in range(3):
    if i == 2:
        frame[:140, :140] = 255
    r = adapter.encode(frame, 0 if i == 0 else 33.33)
    print(i, "computed", r.computed_tokens, "reused", r.reused_tokens, "shape", tuple(r.features.shape))
