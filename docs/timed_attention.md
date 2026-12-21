# Time-dependent execution switching

TemporalModeController extends adaptive dispatch with a global four-state
execution mode. It observes the fraction of patch rows due for refresh;
it derives **one additional mode state**, distinct from the per-patch
motion states. It does not change patch refreshes or skip due updates.

| State | Meaning |
|---|---|
| 0 | Settled request for cached execution |
| 1- | Pending request for native dense execution |
| 1 | Settled request for native dense execution |
| 0- | Pending request for cached execution |

Default high/low thresholds: 75% / 50% active rows. A target transition starts
a 100 ms countdown; a stable committed mode changes when the countdown
settles. If the input reverses, the pending target changes and its countdown
restarts. Zero dwell is the matched conventional immediate hysteresis
control. The current committed dense/cached choice is retained during
pending transitions; the cached path still chooses conservative or
selective processing from the original approximation settings and fraction.
Small changing sequences retain the dense fallback. Selective is opt-in,
periodic cache refresh still applies, and a selective-to-conservative
transition restores full attention output. Native dense fallback still
discards the attention cache, so fewer dense-boundary switches may avoid
some cache reinitializations, but fewer switches need not mean lower latency.

```python
from stateof4 import AdaptiveAttentionPolicy, TimedAdaptiveTemporalAttention

# mha is an existing compatible eval-mode attention module;
# temporal is the already prepared TemporalTensor for a frame.
attention = TimedAdaptiveTemporalAttention(mha, policy=AdaptiveAttentionPolicy(
    allow_approximate=True), enter_ms=100., exit_ms=100.)
output = attention(temporal, dt_ms=33.33)
print(output.control_state, output.remaining_ms, output.policy)
```

The default policy is conservative/dense (approximation disabled). Time is
observation-based elapsed milliseconds, not physical hardware state.
Reset the controller and cache together for a new stream or model.

## Matched real-video benchmark

Windows CMD:

```cmd
set PYTHONPATH=src
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --dim 128 --modes dense native_exact native_adaptive_exact native_hysteresis_exact native_timed_exact --output timed_native_benchmark.json
```

The comparison holds the exact patch refresh rule and model weights fixed,
and compares dense, conservative native, instantaneous adaptive, zero-dwell
hysteresis, and four-state timed adaptive. The three adaptive modes opt into
selective attention. Choose --dwell-ms to change the timed entry and exit
duration (default 100). The threshold-based equivalents are native_decoupled,
native_adaptive_decoupled, native_hysteresis_decoupled and
native_timed_decoupled. Record latency, patch and attention row counts,
numerical error, total dispatch switches and dense-boundary switches.
Frame-level state/countdown traces are saved for the hysteresis/timed modes.
No real-video timing result is claimed until the benchmark runs.

The four-state transition policy is algorithmically representable as a
target bit plus timer and committed mode. A classical dwell-time hysteresis
controller with identical rules is behaviorally equivalent. These tests
compare temporal persistence to instantaneous/zero-dwell policies, not
physical four-state storage or a proof of superiority over all binary
controllers. Full model semantic retention and trained model performance
remain separate validation milestones.
