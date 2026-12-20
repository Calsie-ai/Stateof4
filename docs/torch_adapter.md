# Selective PyTorch patch encoding (experimental v0.3.0)

Install the optional dependency group after the release:
`pip install "stateof4[torch]"`. Existing CPU or CUDA PyTorch installations can
be reused. The package still imports without NumPy or PyTorch until their
respective optional APIs are constructed.

## Real selective patch-encoder calls

```python
import numpy as np
import torch
from stateof4 import TemporalGate, TorchPatchEncoder

projection = torch.nn.Conv2d(3, 16, kernel_size=14, stride=14).eval()
gate = TemporalGate(resolution=518, patch_size=14)
adapter = TorchPatchEncoder.from_conv2d(projection, gate)

frame = np.zeros((518, 518, 3), dtype=np.uint8)
first = adapter.encode(frame, dt_ms=0)
unchanged = adapter.encode(frame, dt_ms=33.33)
frame[:140, :140] = 255
changed = adapter.encode(frame, dt_ms=33.33)

print(changed.features.shape)   # (1369, 16)
print(changed.computed_tokens)  # 100
print(changed.reused_tokens)    # 1269
```

The first observation encodes every patch. A repeated frame may call no
encoder at all; a sparse update gathers only active patches, runs their
projection, and scatters the resulting features into the full cache. The
returned detached snapshot is copied from the cache to prevent consumers
mutating internal state. Counts describe rows actually submitted to the
patch-local encoder, not attention FLOPs, speedup or billed API tokens.

## Integrating an existing model

Use the original nonoverlapping Conv2d patch projection if it has
kernel/stride equal to the gate patch size, zero padding and dilation one.
Set it to evaluation mode first. Model inputs should use their original
deterministic preprocessing, provided as `preprocess` operating on selected
NCHW patches. For example, a model expecting channel-wise normalization can
provide a function subtracting its mean and dividing by its standard deviation.
The default input scales uint8 values to [0,1].

A custom independent `torch.nn.Module` with input (N,C,P,P) and output (N,D)
can be used directly via `TorchPatchEncoder(encoder, gate)`. The output is a
row-major feature sequence, without position embeddings or CLS tokens. Add
those and invoke the rest of the transformer yourself. This adapter does not
sparsify global attention or reduce sequence length.

## Cache safety

Only use independent patch-local layers, in evaluation mode, with fixed
weights, deterministic patch-local preprocessing and registered inputs.
If the model uses cross-patch operations, stochastic layers, batch-coupled
normalization, different weights, device, dtype, preprocessing, or frame
registration, this cache can be invalid. Explicitly reconstruct or reset
the adapter and cache when changing model configuration or stream. Use
`force_refresh=True` for a fully recomputed frame. Any encoding error resets
the adapter automatically. Do not share one gate with other consumers.
The adapter is not thread-safe and is intended for inference, not training.

Threshold-based reuse is approximate: changes smaller than thresholds may
still affect patch features. Periodic refresh bounds staleness in elapsed
time, not feature error. Even exactly unchanged input patches may have
changed downstream contextual features in global-attention transformers.

## Validation and limitations

Optional tests instrument the projection to verify actual input row counts
and compare high-contrast synthetic input against dense nonoverlapping
Conv2d. They test local feature parity, not full model accuracy or latency.
CPU-only tests are skipped with an explicit reason when PyTorch is absent.
Do not interpret a skipped test as a passed test. The adapter does not
download pretrained models. Full model evaluation remains future work.
