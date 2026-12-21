# Contextual attention repair (experimental)

An unchanged input query may still have a different attention output when
other keys and values change. ContextualTemporalAttention repairs its
softmax sufficient statistics instead of simply reusing the stale output.

For one unchanged query, retain a shifted denominator Z and numerator S:

- Z = sum(exp(score - shift))
- S = sum(exp(score - shift) * value)

When a set A of keys/values changes, subtract the old contributions for A
and add the new contributions for A. Rescale both cached statistics to a
common shift before subtracting. S/Z is the updated context. Changed queries
must be evaluated against all N keys. For A changed rows out of N, a partial
repair computes A*N + 2*(N-A)*A score pairs per head, versus N*N for dense
attention. It can repair unchanged queries without scoring unchanged keys
again. At A/N >= 0.5, the prototype performs a full update instead of repair.
Cold starts, periodic full refreshes, forced refreshes and cancellation
fallbacks are counted, including discarded repair work.

The algebra is exact in real arithmetic; floating-point subtraction and
accumulation can introduce error. The implementation uses shifted weights,
periodic refreshes and a mass/cancellation safety check. This is not a
formal numerical stability guarantee. The output is compared to native
dense attention in tests and benchmark. The supplied feature refresh mask
must truthfully indicate every changed supplied feature, and feature/position
stream assumptions are the same as TemporalAttention.

## Separate contextual temporal state

The contextual tracker compares each updated pre-output-projection vector
with its preceding value. It uses a four-state onset/settling tracker
independent of the spatial gate. By default output_tolerance=0 publishes
changes rather than intentionally reusing stale outputs. With positive
output_tolerance, an unchanged spatial row can retain its last projected
output if the maximum absolute difference between current context and last
published context is below the tolerance; spatial refreshes and full
refreshes publish their rows. The context is still updated by repair.
The state countdown itself does not force a redundant output projection.
This is a deliberate accuracy/computation trade-off, not a proven bound
on downstream model accuracy. The policy is not inherently unique to
four-state logic: the underlying repair identity and threshold can be
implemented without temporal state metadata.

```python
from stateof4 import ContextualTemporalAttention

# mha: compatible eval-mode MultiheadAttention; temporal: TemporalTensor
layer = ContextualTemporalAttention(mha, output_tolerance=0.)
out = layer(temporal, dt_ms=33.33)
print(out.attention_pairs, out.repaired_rows, out.output_rows)
```

Note: the prototype uses explicit matmul/softmax operations, not a fused
CUDA kernel. It stores Q, K, V, numerator, denominator, shift, current and
last-published context, output cache and contextual state/timers.
It may cost more memory or wall time than native fused attention. Dynamic
indices and the numerical safety check synchronize CUDA. It supports
the same fixed stream, eval-mode standard unmasked self-attention constraints
as the original adapter, not arbitrary pretrained LLMs.

## Local real-video test

Windows CMD:

```cmd
set PYTHONPATH=src
python -m unittest discover -s tests -v
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --dim 128 --modes dense native_binary_threshold native_decoupled native_selective_decoupled native_context_decoupled native_context_gate --output contextual_benchmark.json
```

All modes use identical decoded frames and model weights. Conservative,
fixed selective, contextual repair, and contextual output gate use the same
threshold-based spatial refresh. Native_context_gate uses a provisional
pre-projection tolerance of 0.001 (change via --context-tolerance). Use
native_exact, native_selective_exact and native_context_exact for exact pixel
refresh comparisons. The report includes actual query-key score-pair counts
per head (old and new changed-key scores both counted), output projection
row reuse, latency, error and logical cache memory. GPU/PyTorch results are
not measured until the command runs. The lightweight independent NumPy
identity test validates the algebra, not the implementation's GPU speed.
