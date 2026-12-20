# Model-independent TemporalGate

The gate schedules spatial patch updates; it never invokes an AI model. The base package has no dependencies; the gate requires only NumPy. Install with `pip install "stateof4[gate]"` after the corresponding v0.2.0 package release.

## API

```python
import numpy as np
from stateof4 import TemporalGate

gate = TemporalGate(resolution=518, patch_size=14, persistence_ms=250)
frame = np.zeros((518, 518, 3), dtype=np.uint8)
first = gate.update(frame, dt_ms=0)
# Recompute all selected patch features and commit to your cache.
second = gate.update(frame, dt_ms=33.33)
print(second.active_tokens, second.reusable_tokens, second.pruning_ratio)
```

First frame or reset: every patch is active; a subsequent identical frame below the maximum cache age can be fully eligible for reuse. Results expose read-only 2D arrays `active_mask`, `states`, `remaining_ms` and `cache_age_ms`, as well as row-major flattened `active_indices`, active/reusable counts, and a fractional pruning ratio (0–1). Cache age records time since the gate last scheduled a refresh, assuming the caller completed it.

## Timed states

The gate calculates patch-local RGB L-infinity differences (absolute change for grayscale) from the previous observation. Hysteresis assigns an activity target bit; the remaining timer begins at persistence_ms whenever that target flips. A target of zero/one with a positive timer is 0-/1-, respectively; otherwise it is 0/1. A return to low activity therefore stays active during the pending 0- interval. These software states measure elapsed/remaining logical time, not physical material voltage or decay.

Active patches include motion, pending transitions, threshold crossings, difference from the last scheduled cache reference, and patches whose age reaches max_reuse_ms. The reference comparison guards against cumulative changes even if each change is small; thresholds can still miss changes. An optional forced refresh marks all patches active. Resolution must be an exact multiple of the patch size, with input resized and registered by the caller. The gate itself does not estimate camera motion.

## Integration contract

1. Start with an empty cache and a new gate.
2. Compute fresh features for every active index and store in the cache.
3. Reuse cached features for inactive indices if the model permits approximation.
4. Call update again only after successfully committing the scheduled updates. On failure, reset the gate and discard the external cache. Call reset on a stream change or force_refresh on a scene cut.
5. Validate feature and task quality against a dense baseline.

The included `examples/temporal_gate.py` illustrates an independent patch feature cache. Real global-attention transformers have cross-token dependencies; a prior context feature can be stale even when that patch's pixels have not changed. The generic gate does not patch arbitrary transformer attention, remove text tokens, or alter API token billing. The original DINOv2 engine remains separate and unchanged.

## Evaluation

Report gate mask counts separately from actually skipped operations, full model latency, memory, and task accuracy. Include refresh costs and cache overhead. Tiny CPU-only unit tests verify cold start, motion persistence, cumulative drift, bounded cache age, input validation and row-major patch layout. No vision model or GPU performance benchmark is included in these tests.
