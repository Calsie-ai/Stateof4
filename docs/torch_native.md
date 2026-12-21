# PyTorch-native temporal gate and patch encoder

The optional TorchTemporalGate and TorchNativePatchEncoder implement the same
three gate refresh policies on already device-resident uint8 frames. They
retain numerical four-state codes (0=0, 1=1, 2=0-, 3=1-), float64 timers,
boolean masks and feature caches on the input device using PyTorch operations.
No CPU-array metadata conversion is needed. The base NumPy constructor
configuration is reused; the torch extra still includes NumPy.

```python
import torch
from stateof4 import (
    TorchTemporalGate, TorchNativePatchEncoder, AdaptiveTemporalAttention,
    AdaptiveAttentionPolicy,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gate = TorchTemporalGate(518, 14, refresh_policy="decoupled_exact", device=device)
projection = torch.nn.Conv2d(3, 128, 14, stride=14).to(device).eval()
encoder = TorchNativePatchEncoder.from_conv2d(projection, gate)
mha = torch.nn.MultiheadAttention(128, 4, batch_first=True).to(device).eval()
attention = AdaptiveTemporalAttention(mha,
    policy=AdaptiveAttentionPolicy(allow_approximate=True))
frame = torch.zeros(518, 518, 3, dtype=torch.uint8, device=device)
temporal = encoder.encode(frame, 0)
result = attention(temporal)
```

The new encoder returns TemporalTensor directly rather than EncodedFrame.
Do not pass the result through TensorAdapter again. Feed every frame in
order, use elapsed milliseconds, and reset both encoder and attention on
stream, weights, layout, device or preprocessing changes. Native feature
snapshots are independent of future cache updates. The HWC RGB or HW
grayscale input must already be on the encoder device. Existing NumPy
TemporalGate and TorchPatchEncoder interfaces remain unchanged.

## Reproducible real-video comparison (explicit local GPU workload)

Windows CMD from the repository root:

```cmd
set PYTHONPATH=src
python -m unittest discover -s tests -v
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --dim 128 --modes dense binary_threshold decoupled native_decoupled decoupled_exact native_exact adaptive_exact native_adaptive_exact --output native_video_benchmark.json
```

Select the exact same video as before. Use --device cpu if necessary.
GPU runs are opt-in by the user's local command. The runner preserves its
seven original defaults and adds optional native_coupled, native_decoupled,
native_exact, native_adaptive_exact modes. The matched NumPy/native refresh
masks are asserted equal when both modes are included. All modes use the same
weights, decoded frames, timing methodology and model dimensions; the native
pipeline times one raw-frame transfer and the device-resident gate.
Persistent cache payload and feature/attention error remain measured.
This is real video with random-weight patch projection and one self-attention,
not semantic model accuracy. No model downloads, heavy tasks on package
import, or external calls.

## Remaining limitations

This is PyTorch-native, not a custom fused CUDA kernel. Dynamic nonzero()
on CUDA can synchronize; adaptive dispatch also reads a scalar mask count.
Patchification, reference updates, metadata snapshots and feature snapshots
still have memory cost. The input is decoded/resized on CPU in this benchmark,
so each native pipeline still transfers a raw frame. Exact pixel changes can
refresh many rows in compressed/noisy footage. Conservative attention still
computes all queries if any supplied feature row changes; selective remains
approximate. No actual GPU speedup or full-model accuracy has been established
for the native path until the new benchmark is executed. CPU PyTorch parity
tests cover all refresh policies and direct feature/attention integration.

## Matched native binary control

The research-only TorchBinaryReferenceGate uses the same device patch layout,
reference-refresh function, thresholds, age limit, cached projection and
conservative attention implementation as the native four-state gate.
It omits motion hysteresis, temporal transitions and countdown calculation.
Zero metadata placeholders only satisfy the shared encoder interface; they
are not meaningful temporal information. The reference snapshot and feature
cache remain device-resident for both methods.

Run the matched comparison, on the same local video and hardware:

```cmd
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --dim 128 --modes dense native_binary_threshold native_decoupled native_binary_exact native_exact --output matched_native_benchmark.json
```

The runner asserts equal binary/four-state refresh masks plus patch/output
parity between each matched native pair (rtol=1e-5, atol=1e-6). It measures
the cost of additionally maintaining time-aware state in the current
implementation. The paired threshold and exact cache policies intentionally
make the same refresh decisions, so they cannot show fewer patch calculations
from four-state logic alone. A later state-dependent computation policy or
task-level temporal evaluation would be needed to test additional benefits.
Repeat across videos and runs; a single timing result may vary with GPU load.
