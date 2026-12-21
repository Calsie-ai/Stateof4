"""Time-dependent execution control for an adaptive temporal attention layer."""
from dataclasses import dataclass
import math

from .adaptive_attention import AdaptiveAttentionFrame, AdaptiveAttentionPolicy, AdaptiveTemporalAttention
from .states import TemporalState


@dataclass(frozen=True)
class ModeDecision:
    policy: str
    state: TemporalState
    committed_dense: bool


class TemporalModeController:
    """Four-state persistence for the dense/cached mode boundary.

    Target 1 requests dense execution; target 0 requests cached execution.
    Distinct high/low thresholds implement hysteresis. A target change starts
    a countdown; the committed mode changes only once the countdown settles.
    Zero dwell is the matched conventional hysteresis control. This is a
    spatiotemporal execution-state machine, not an object-presence detector.
    """

    def __init__(self, *, policy=None, enter_ms=100., exit_ms=100., low_fraction=.5):
        self.policy = policy if policy is not None else AdaptiveAttentionPolicy()
        if not isinstance(self.policy, AdaptiveAttentionPolicy):
            raise TypeError("policy must be AdaptiveAttentionPolicy")
        if not math.isfinite(low_fraction) or not 0 <= low_fraction < self.policy.dense_fraction:
            raise ValueError("low_fraction must be below the dense threshold")
        if any(not math.isfinite(v) or v < 0 for v in (enter_ms, exit_ms)):
            raise ValueError("dwell times must be finite and nonnegative")
        self.enter_ms = float(enter_ms)
        self.exit_ms = float(exit_ms)
        self.low_fraction = float(low_fraction)
        self.reset()

    def reset(self):
        self.state = TemporalState(0)
        self.committed_dense = False

    def update(self, total: int, active: int, dt_ms: float) -> ModeDecision:
        if type(total) is not int or type(active) is not int or not 0 <= active <= total or total < 1:
            raise ValueError("require integer counts 0 <= active <= total, total > 0")
        if not math.isfinite(dt_ms) or dt_ms < 0:
            raise ValueError("dt_ms must be finite and nonnegative")
        ratio = active / total
        old_target = self.state.target
        if old_target:
            target = int(ratio > self.low_fraction)
        else:
            target = int(ratio >= self.policy.dense_fraction)
        if target != old_target:
            self.state = TemporalState(target, self.enter_ms if target else self.exit_ms)
        else:
            self.state = self.state.advance(dt_ms)
        if self.state.remaining_ms == 0:
            self.committed_dense = bool(target)
        # The small-sequence guard is identical to the instantaneous policy.
        if self.committed_dense or (active > 0 and total < self.policy.min_selective_tokens):
            choice = "dense"
        elif active > 0 and self.policy.allow_approximate and ratio <= self.policy.selective_fraction:
            choice = "selective"
        else:
            choice = "conservative"
        return ModeDecision(choice, self.state, self.committed_dense)


@dataclass(frozen=True)
class TimedAttentionFrame(AdaptiveAttentionFrame):
    control_state: str
    remaining_ms: float
    committed_dense: bool


class TimedAdaptiveTemporalAttention(AdaptiveTemporalAttention):
    """Adaptive self-attention with millisecond-persistent execution switching.

    Uses one scalar mode state derived from the patch refresh mask. The
    per-patch gate remains unchanged; all due patch updates are executed.
    Conservative mode remains dense-equivalent under the original cache
    validity conditions. Approximate selective attention is still opt-in.
    """

    def __init__(self, attention, *, policy=None, enter_ms=100., exit_ms=100.,
                 low_fraction=.5, max_reuse_steps=8):
        self.controller = TemporalModeController(policy=policy, enter_ms=enter_ms,
                                                exit_ms=exit_ms, low_fraction=low_fraction)
        super().__init__(attention, policy=self.controller.policy, max_reuse_steps=max_reuse_steps)

    def reset(self):
        super().reset()
        self.controller.reset()

    def __call__(self, temporal, dt_ms: float, *, force_refresh: bool = False):
        return self.forward(temporal, dt_ms, force_refresh=force_refresh)

    def forward(self, temporal, dt_ms: float, *, force_refresh: bool = False):
        try:
            x, mask, signature = self._validate_input(temporal)
            decision = self.controller.update(int(x.shape[0]), int(mask.sum().item()), dt_ms)
            result = self._execute(temporal, x, signature, decision.policy, force_refresh)
            return TimedAttentionFrame(result.features, result.query_rows, result.kv_rows,
                                       result.full_refresh, result.policy, decision.state.state.value,
                                       decision.state.remaining_ms, decision.committed_dense)
        except Exception:
            self.reset()
            raise
