# Decoupled temporal state and feature refresh (v0.5.0 development)

The TemporalGate continues to track four motion states and countdowns from
consecutive observations, independently of the last cached feature refresh.
Existing users retain the default coupled policy.

```python
from stateof4 import TemporalGate

gate = TemporalGate(resolution=518, patch_size=14,
                    refresh_policy="decoupled_exact")
```

Use the gate in the existing TorchPatchEncoder and TensorAdapter pipeline.
The refresh mask, not the state code, determines which feature rows are
recomputed. All temporal state values, transition countdowns and cache ages
remain available. Reset the gate and feature cache together on configuration
or stream changes. The feature-space input to attention must be the original
features; augmented temporal channels themselves can change on reuse, so do
not use the same mask for augmented input without a separate validity rule.

| Policy | Feature refresh rule |
|---|---|
| coupled (default) | Motion target, target changes, pending countdown, thresholded reference drift, cache expiry or forced refresh |
| decoupled | Thresholded difference from last refreshed pixels, cache expiry or forced refresh |
| decoupled_exact | Any pixel difference from last refreshed pixels, cache expiry or forced refresh |

All three refresh every patch on cold start. Decoupled threshold mode is
approximate because small pixel changes may be ignored. Exact mode preserves
deterministic patch-local feature equivalence as long as every changed patch
is refreshed and model/preprocessing/positions stay fixed; it can refresh
more rows than threshold-based modes when there are small changes or noise.
Neither guarantees full-model parity under contextual selective attention.
The states describe **motion**, not object identity or object presence;
if motion stops, a pending activation may reverse toward inactivity.

## Lightweight reproducible comparison

```cmd
set PYTHONPATH=src
python experiments\benchmark_decoupled.py
```

The script runs twenty synthetic 4x4 grayscale observations with four patches
and a deterministic three-dimensional linear patch feature. It compares
dense, matched binary threshold caching (no state tracking), coupled,
decoupled threshold and decoupled exact. It writes decoupled_benchmark.json
with per-frame refresh masks, state/countdown traces and error. The run
asserts identical four-state timelines, binary threshold vs decoupled mask
parity, and exact cached feature parity with dense.

Local CPU NumPy result on this specific toy sequence:

| Method | Computed rows / 80 | Reuse | RMSE |
|---|---:|---:|---:|
| Dense | 80 | 0% | 0 |
| Binary threshold | 10 | 87.5% | 0.01484 |
| Coupled | 25 | 68.75% | 0.00036 |
| Decoupled threshold | 10 | 87.5% | 0.01484 |
| Decoupled exact | 11 | 86.25% | 0 |

Exact decoupled mode refreshes 14 fewer rows than coupled (56% reduction)
on this example while preserving dense patch features. Decoupled threshold
mode performs the same refresh decisions as an equivalent binary reference
cache; its additional output is temporal metadata, not intrinsically fewer
operations. These are measured synthetic feature-row counts, not measured
wall-clock speedups, pretrained-task accuracy, energy or end-to-end video
model performance. No model/GPU downloads or paid APIs are involved.
