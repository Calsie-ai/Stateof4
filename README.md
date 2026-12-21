# Stateof4 — Spatiotemporal Logic
 
Author: Sajan Giri.

Experimental research software for representing a binary target together with its transition time, and using temporal persistence to avoid unnecessary visual transformer computation.

## Install

From [PyPI](https://pypi.org/project/stateof4/) (versioned features require the corresponding release):

```sh
pip install stateof4
pip install "stateof4[gate]"
pip install "stateof4[torch]"
pip install "stateof4[vision]"
```

For development, from the repository root:

```sh
pip install -e .
```

The core uses only Python's standard library. The optional generic gate uses NumPy. Vision extras require PyTorch, OpenCV, NumPy and Transformers; install a suitable CUDA-enabled PyTorch build separately if needed.

## Architecture baseline

| Module | Purpose |
|---|---|
| TemporalState | Four-state representation of time and transitions |
| TemporalGate | Identify relevant spatial and temporal changes |
| TorchPatchEncoder | Avoid redundant patch computation |
| InformationExtractor | Extract and compress temporal events |
| LLMAdapter | Deliver compact, optionally annotated information to AI models |
| TensorAdapter (v0.5.0 dev) | Deliver aligned four-state metadata and features directly to tensor-based models |
| TemporalAttention (v0.5.0 dev) | Reuse attention projections and optionally cached query outputs |

## Definition

| Symbol | Meaning |
|---|---|
| 0 | Settled zero |
| 1 | Settled one |
| 0− | Pending transition toward zero |
| 1− | Pending transition toward one |

A reference state is represented by `(b, τ)` where `b ∈ {0,1}` represents the target and `τ ≥ 0` is remaining settling time in milliseconds.

```python
from stateof4 import TemporalState, AND
x = TemporalState(1, 100)
print(x.state.value)             # 1-
print(x.advance(100).state.value) # 1
print(AND(x, TemporalState(0)).state.value) # 0 (early resolution)
```

See [theory](docs/theory.md) for formal definitions, the reference gate semantics, and the physical-material hypothesis. The conservative reference gate algebra is a proposed starting point, not a verified reconstruction of earlier experiments.

## Model-independent temporal token gate (v0.2.0)

```python
import numpy as np
from stateof4 import TemporalGate

gate = TemporalGate(resolution=518, patch_size=14, persistence_ms=250)
frame = np.zeros((518, 518, 3), dtype=np.uint8)
result = gate.update(frame, dt_ms=0)
# Recompute and cache every selected patch feature before the next update.
print(result.active_mask, result.reusable_tokens, result.pruning_ratio)
```

The gate identifies patches eligible for approximation through cache reuse. It does not automatically accelerate arbitrary models. See [integration documentation](docs/temporal_gate.md) and a [tiny independent-patch cache example](examples/temporal_gate.py). Reset the gate and cache together if a scheduled update fails.

For v0.5.0 development, choose `refresh_policy="decoupled_exact"` to
refresh features only on actual patch pixel changes or explicit/periodic
refreshes while independently advancing temporal states. A threshold-based
`decoupled` option is also available. See [decoupled computation](docs/decoupled_computation.md)
for semantics, comparison with binary caching and the tiny NumPy benchmark.

## Selective PyTorch patch encoder (v0.3.0, experimental)

```python
import numpy as np
import torch
from stateof4 import TemporalGate, TorchPatchEncoder

projection = torch.nn.Conv2d(3, 16, kernel_size=14, stride=14).eval()
adapter = TorchPatchEncoder.from_conv2d(projection, TemporalGate())
frame = np.zeros((518, 518, 3), dtype=np.uint8)
first = adapter.encode(frame, dt_ms=0)
encoded_second = adapter.encode(frame, dt_ms=33.33)
print(encoded_second.computed_tokens, encoded_second.reused_tokens)
```

The adapter skips actual patch-local encoder calls on inactive rows and reconstructs a full sequence from cached features. It does not skip arbitrary transformer attention or guarantee equivalent output. See [PyTorch integration](docs/torch_adapter.md) for preprocessing, model compatibility, validation and cache safety.

## Temporal information extraction and LLM context (v0.4.0, experimental)

```python
import numpy as np
from stateof4 import TemporalGate, InformationExtractor, LLMAdapter

gate = TemporalGate(8, 4)
extractor = InformationExtractor()
frame = np.zeros((8, 8, 3), dtype=np.uint8)
first = extractor.update(gate.update(frame, 0), timestamp_ms=0)
frame[:4, :4] = 255
second = extractor.update(gate.update(frame, 33.33), timestamp_ms=33.33)
context = LLMAdapter().prepare([first, second], question="What changed?")
print(context.text)
```

The extractor records an initial categorical state map and subsequent temporal
state deltas as exact patch-index ranges. The adapter produces provider-neutral
JSON and accepts optional external annotations and caller-supplied token
counting; it does not call an LLM. See [information extraction](docs/information_extraction.md)
for timing, stream, context-budget and reconstruction semantics.

## Direct four-state tensor interface (v0.5.0 development)

```python
from stateof4 import TensorAdapter

temporal = TensorAdapter.prepare(encoded_second)  # EncodedFrame from the PyTorch example
features = temporal.features      # [N, D], original features
combined = temporal.augmented()   # [N, D+7], for a custom model
indices, updated = temporal.active_rows()
```

The interface retains the four state codes, countdown, cache age and refresh
mask alongside the feature tensor on the same device. No JSON or text
tokenization is needed. See [tensor integration](docs/tensor_adapter.md)
for a runnable CPU example and compatibility limits. A pretrained model
does not automatically accept the expanded input or skip attention.

## Four-state temporal attention (v0.5.0 development)

```python
import torch
from stateof4 import TemporalAttention

# temporal is the TemporalTensor from the preceding example
d = temporal.features.shape[1]
mha = torch.nn.MultiheadAttention(d, 2, batch_first=True).eval()
attention = TemporalAttention(mha, selective_queries=True)
result = attention(temporal)
print(result.query_rows, result.kv_rows, result.attention_pairs)
```

The wrapper caches K/V projections while retained query rows attend to all
keys and values. Its default policy refreshes all queries on input change;
selective queries are opt-in and approximate. Full refreshes are periodic.
See [temporal attention](docs/temporal_attention.md) for the CPU example,
correctness conditions, limitations and operation-count interpretation.
This does not automatically accelerate an arbitrary pretrained transformer.

For reproducible small CPU timing, numerical error and cache comparisons,
see [attention benchmark](docs/benchmark_attention.md).

### Adaptive attention

```python
from stateof4 import AdaptiveTemporalAttention, AdaptiveAttentionPolicy

adaptive = AdaptiveTemporalAttention(mha, policy=AdaptiveAttentionPolicy(
    allow_approximate=True))
result = adaptive(temporal)
print(result.policy, result.query_rows, result.kv_rows)
```

Adaptive dispatch chooses native dense, conservative, or selective attention
from the refresh-mask fraction and token count. Approximation is opt-in.
See [adaptive attention](docs/adaptive_attention.md) for switching rules,
cache correctness, limitations and benchmark instructions.

### Time-dependent adaptive switching

`TimedAdaptiveTemporalAttention` uses a separate four-state mode controller
with elapsed-time settling before switching between cached and native
dense attention. Its zero-dwell binary hysteresis control and instantaneous
adaptive baseline are benchmarkable. See [timed attention](docs/timed_attention.md).

## Vision application

The existing DINOv2 engine combines camera translation estimation, RGB hysteresis, time-dependent pixel activity, spatial patch gating, attention-level KV reuse, and fallback to native dense inference.

```sh
pip install -e ".[vision]"
stateof4-vision --source traffic.mp4 --display
stateof4-vision --source traffic.mp4 --benchmark --max-frames 60
```

The commands require appropriate video data and may download model weights. No GPU benchmark runs during package installation. The historical Colab script is retained in `experiments/` for reference and must be run deliberately in a suitable environment.

For an opt-in real-video benchmark using a small local random-weight
patch-and-attention model, see [video pipeline benchmark](docs/benchmark_video_pipeline.md).
This is explicitly separate from the pretrained DINOv2 experiment.

## Device-native tensor execution (v0.5.0 development)

`TorchTemporalGate` and `TorchNativePatchEncoder` keep the four-state
metadata, cache and patch selection in PyTorch on the input device.
The native encoder returns a TemporalTensor directly, ready for temporal
attention. See [native tensor execution](docs/torch_native.md) for usage,
matched NumPy/device parity testing and the opt-in video benchmark.
Matched native binary controls allow isolating the overhead of four-state
metadata without conflating CPU and GPU cache implementation.

## Contextual attention repair (experimental)

`ContextualTemporalAttention` updates unchanged-query contexts when keys
or values change, with an optional four-state contextual output gate.
See [contextual attention](docs/contextual_attention.md) for the repair
identity, limitations and real-video comparison.

## Packed projection and compiled gate (experimental)

Test fewer Q/K/V projection calls and an opt-in graph-compiled native
gate against matched binary controls. See [packed execution](docs/packed_execution.md)
for local video benchmark commands, parity checks, and limitations.

## Original Eventful Transformer comparison (experimental)

FourStateTokenPolicy supports state-dependent feature-space selection inside
the authors' original EventfulBlock, with matched uniform-threshold controls.
See [Eventful Transformer benchmark](docs/eventful_benchmark.md) for setup,
scope and local validation.

## Evidence and limitations

See [reproduction notes](docs/reproduction.md). The software demonstrates a prototype, not peer-reviewed proof of speedup, memory or energy savings, physical four-state storage, or quantum behavior. Mask-inactive tokens are only candidates for reuse: dense fallback and cache initialization still run all tokens. Cached context can become stale, and parity with a dense model is not ground-truth accuracy.

## License

Licensed under the [MIT License](LICENSE). Third-party dependencies and model weights remain subject to their respective licenses.

## Release status

Development v0.5.0.dev0; v0.4.0 remains the previous published alpha release. Development builds are not published by the release workflow. See [validation notes](docs/validation_v0.4.0.md) for local unit tests and author-reported Windows smoke tests. Full-model, GPU, semantic-retention and performance validation remain separate milestones.
