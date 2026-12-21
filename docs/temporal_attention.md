# TemporalAttention (experimental v0.5.0 development)

A model-facing adapter for an existing eval-mode PyTorch MultiheadAttention.
It consumes the TemporalTensor from TensorAdapter and retains cached key,
value and attention output tensors. The four-state gate's refresh mask
controls which feature rows need new projections; it is not an attention mask.
Each evaluated query still attends to the entire spatial sequence.

## Two policies

| Policy | Keys & values | Query rows | Semantics |
|---|---|---|---|
| Default | Refresh flagged rows | All if any input row refreshed; none on idle | Dense-equivalent over the supplied feature sequence if unflagged inputs did not change, up to numerical tolerance |
| selective_queries=True | Refresh flagged rows | Only flagged rows | Approximate; cached inactive attention outputs can become stale |

Both policies perform a full refresh on cold start, force_refresh=True,
and every max_reuse_steps observations after the last full refresh
(default eight). This refreshes attention from its supplied features,
not the upstream patch encoder. A gate's inactive state is a reuse
decision for its patch projection, not proof that attention is unchanged.

## Minimal CPU integration

```python
import numpy as np
import torch
from stateof4 import (
    TemporalGate, TorchPatchEncoder, TensorAdapter, TemporalAttention,
)

gate = TemporalGate(8, 4)
projection = torch.nn.Conv2d(3, 8, 4, stride=4).eval()
encoder = TorchPatchEncoder.from_conv2d(projection, gate)
mha = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
attention = TemporalAttention(mha, selective_queries=True, max_reuse_steps=8)

frame = np.zeros((8, 8, 3), dtype=np.uint8)
first = attention(TensorAdapter.prepare(encoder.encode(frame, 0)))
frame[:4, :4] = 255
second = attention(TensorAdapter.prepare(encoder.encode(frame, 33.33)))
print(second.features.shape)  # full sequence [4, 8]
print(second.query_rows, second.kv_rows, second.attention_pairs)  # 1 1 4
```

Use selective_queries=False to refresh all queries on any input change.
The random local weights above only demonstrate the interface, not
task accuracy. No pretrained model is downloaded.

## Interpretation of work counters

For N=1369 and A=100 refreshed patches (not a cold/periodic refresh),
dense self-attention evaluates N*N = 1,874,161 query-key pairs per head.
Selective self-attention evaluates A*N = 136,900 (92.7% fewer pairs).
The default policy instead evaluates N*N pairs if A>0 but reuses
the other N-A key/value projections. Counts are logical pair and
projection counts, not measured FLOPs, memory savings, latency or energy.
The cache itself requires additional memory; actual speed depends on
hardware, kernel efficiency, gathers, copies, and other model layers.

## Constraints and correctness

- This is a single fixed spatial stream. Supply every successive observation
  in order, with the mask relative to the prior call. Use one adapter per
  stream and per layer. Reset when geometry, position assignments, weights,
  policy, device, dtype or stream changes, or if an upstream update fails.
- Use a standard same-dimension eval-mode MultiheadAttention layer.
  No causal, padding or additive attention masks, extra bias/zero tokens,
  rotary positions, cross-attention or training support. The input must
  already contain the correct model-specific positional information.
- The adapter is an inference wrapper, not a torch.nn.Module replacement
  or a plug-and-play adapter for pretrained LLMs. Use the original D-wide
  features; do not pass the D+7 augmented tensor unless the attention
  weights were explicitly configured/trained for that dimension.
- In default mode the dense-equivalence condition applies only to the
  supplied features and a truthful refresh mask, not the original video.
  In selective mode even inactive output rows can change in dense
  attention because other keys/values have changed.
- Do not blindly pass the input gate mask to a later transformer layer:
  contextual attention can change every output row. Recompute all or
  derive a new layer-appropriate refresh policy. Residuals, normalization,
  positional embeddings and MLPs are outside this adapter.
- Validation remains incomplete: the CPU PyTorch unit tests test numerical
  dense parity, selective behavior, refresh and recovery, but must run
  in an environment with PyTorch installed. No GPU, full-model or
  performance benchmark has been performed for this adapter.
