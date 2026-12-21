# Adaptive temporal attention (v0.5.0 development)

`AdaptiveTemporalAttention` automatically dispatches between native dense,
conservative and selective attention using the gate refresh mask and input
size. It wraps the same supported eval-mode MultiheadAttention architecture
as TemporalAttention. It does not modify model weights.

```python
from stateof4 import AdaptiveAttentionPolicy, AdaptiveTemporalAttention

# mha: existing compatible eval-mode torch.nn.MultiheadAttention
# temporal: TemporalTensor from TensorAdapter
policy = AdaptiveAttentionPolicy(allow_approximate=True)
attention = AdaptiveTemporalAttention(mha, policy=policy)
output = attention(temporal)
print(output.policy, output.query_rows, output.kv_rows)
```

The default policy disables approximate selective execution. Set
allow_approximate=True only when approximate contextual output is appropriate.

| Ordered condition | Selected mode |
|---|---|
| No refreshed rows | Conservative |
| Changing input with fewer than 256 tokens, or at least 75% refreshed | Native dense |
| Approximation enabled and at most 50% refreshed | Selective |
| Otherwise | Conservative |

The 256-token size is motivated by the initial CPU benchmark (64 and 256
tokens); the fractions are provisional and configurable, not universal
crossover points or error bounds. `min_selective_tokens`,
`selective_fraction` and `dense_fraction` are policy parameters.

Native dense execution discards the temporal cache and therefore the next
cached call cold-starts. A selective-to-conservative transition forces a
full attention refresh, even on idle input, before claiming conservative
semantics. Cold starts, full refreshes and dispatch overhead are counted.
A GPU implementation would also incur a host synchronization for the
mask count; no GPU performance claim is made.

Conservative mode requires unchanged unflagged inputs for dense numerical
equivalence. Selective mode is approximate; the policy does not estimate
an error bound or automatically validate task accuracy. Reset when the
model, stream, positions, device or dtype changes. A dense fallback does
not refresh upstream encoder features. See the original temporal-attention
constraints in [temporal_attention.md](temporal_attention.md).

Run the small CPU benchmark (Windows CMD):

```cmd
set PYTHONPATH=src
python experiments\benchmark_attention.py --output adaptive_attention_benchmark.json
```

The runner compares all three fixed policies and adaptive-safe/adaptive-fast.
Safe uses default conservative/dense dispatch; fast allows selective
dispatch. The report includes per-frame dispatch, timing, numerical error
and logical cache bytes. The same weights and exact synthetic masks are
used for all methods. No accuracy or speedup is claimed until the adaptive
benchmark is actually executed. No pretrained model downloads are needed.
