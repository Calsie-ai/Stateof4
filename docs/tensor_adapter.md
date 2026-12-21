# Direct four-state tensor integration (v0.5.0 development)

`TensorAdapter.prepare(encoded)` consumes the existing `EncodedFrame` from
`TorchPatchEncoder` and returns a `TemporalTensor`. No JSON, text tokenizer,
model download or external API is involved.

| Field | Shape | Type / meaning |
|---|---|---|
| features | N × D | Original floating feature snapshot (shared, not copied) |
| state_codes | N | uint8: 0=0, 1=1, 2=0-, 3=1- |
| remaining_ms | N | float64 remaining transition time in milliseconds |
| cache_age_ms | N | float64 age of last scheduled refresh in milliseconds; zero for refreshed rows |
| active_mask | N | boolean refresh decision for this frame |
| grid_shape | two integers | Grid height and width; all rows are row-major |

All numeric tensors are on the feature tensor's device. Treat them as
read-only. The codes are categorical, not numerical magnitudes. Activity
and state are distinct (e.g., initial states are 0 but all patches refresh).
The adapter preserves the existing feature representation and adds metadata;
it does not claim a physical four-state memory cell or compact bit packing.

```python
import numpy as np
import torch
from stateof4 import TemporalGate, TorchPatchEncoder, TensorAdapter

gate = TemporalGate(resolution=8, patch_size=4)
projection = torch.nn.Conv2d(3, 16, 4, stride=4).eval()
encoder = TorchPatchEncoder.from_conv2d(projection, gate)
frame = np.zeros((8, 8, 3), dtype=np.uint8)
encoder.encode(frame, 0)
frame[:4, :4] = 255
temporal = TensorAdapter.prepare(encoder.encode(frame, 33.33))

# Original features for compatible downstream neural layers.
features = temporal.features.unsqueeze(0)  # [1, N, D]

# Combined tensor for a custom model configured for D+7 channels.
x = temporal.augmented().unsqueeze(0)
model = torch.nn.Linear(16 + 7, 8).eval()
with torch.no_grad():
    y = model(x)

# Rows actually refreshed, with original spatial indices.
indices, updated_features = temporal.active_rows()
```

The seven appended channels are four one-hot states in code order,
remaining time in seconds, cache age in seconds, and the active mask
(0 or 1). The augmented tensor uses the feature dtype by default;
an explicit floating dtype such as torch.float32 can be passed.
The separate timing tensors preserve the float64 gate values.

The example exercises the numerical interface, not a trained AI task.
A custom downstream model must learn to use the temporal channels.
Existing pretrained models require their original feature width, correct
projection, preprocessing, position embeddings, special tokens and
a compatible integration. Do not pass augmented features directly to
unmodified pretrained models. A normal transformer still attends to the
full sequence; active rows alone lack full context. Selective attention,
KV reuse, training, semantic accuracy and end-to-end speedup remain
separate validation milestones. Added metadata consumes memory rather
than inherently reducing it.
