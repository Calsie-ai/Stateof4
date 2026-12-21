"""Adaptive dispatch among native dense and the two temporal policies."""
from dataclasses import dataclass
import math

from .temporal_attention import AttentionFrame, TemporalAttention


@dataclass(frozen=True)
class AdaptiveAttentionPolicy:
    """Tunable initial heuristics, not an automatically learned error bound."""
    allow_approximate: bool = False
    min_selective_tokens: int = 256
    selective_fraction: float = 0.50
    dense_fraction: float = 0.75

    def __post_init__(self):
        if type(self.allow_approximate) is not bool:
            raise TypeError("allow_approximate must be bool")
        if type(self.min_selective_tokens) is not int or self.min_selective_tokens < 1:
            raise ValueError("min_selective_tokens must be a positive integer")
        if (not math.isfinite(self.selective_fraction)
                or not math.isfinite(self.dense_fraction)
                or not 0 <= self.selective_fraction < self.dense_fraction <= 1):
            raise ValueError("require 0 <= selective_fraction < dense_fraction <= 1")

    def choose(self, total: int, active: int) -> str:
        """Select a policy using the gate's refresh mask, not state-code magnitude."""
        if type(total) is not int or type(active) is not int or not 0 <= active <= total or total < 1:
            raise ValueError("require integer counts 0 <= active <= total, total > 0")
        if active == 0:
            return "conservative"
        ratio = active / total
        if total < self.min_selective_tokens or ratio >= self.dense_fraction:
            return "dense"
        if self.allow_approximate and ratio <= self.selective_fraction:
            return "selective"
        return "conservative"


@dataclass(frozen=True)
class AdaptiveAttentionFrame(AttentionFrame):
    """Attention output, actual work counters, and selected policy."""
    policy: str


class AdaptiveTemporalAttention(TemporalAttention):
    """Native dense fallback plus conservative/selective temporal caching.

    Approximate output reuse is disabled by default. Transitions from
    selective to conservative force a full refresh, so approximate outputs
    are never silently reused by conservative mode. Native dense fallback
    discards the temporal cache; re-entry incurs a cold refresh. All base
    TemporalAttention input/stream constraints apply. Only forward inference
    is supported. Thresholds are tunable initial heuristics, not a guarantee
    of speed or numerical error. Reset on model or stream changes.
    """

    def __init__(self, attention, *, policy=None, max_reuse_steps: int = 8):
        if policy is None:
            policy = AdaptiveAttentionPolicy()
        if not isinstance(policy, AdaptiveAttentionPolicy):
            raise TypeError("policy must be AdaptiveAttentionPolicy")
        self.policy = policy
        super().__init__(attention, max_reuse_steps=max_reuse_steps)

    def reset(self):
        super().reset()
        self._last_policy = None

    def _execute(self, temporal, x, signature, choice, force_refresh):
        torch = self._torch
        n = int(x.shape[0])
        if choice == "dense":
            # Invalidate the attention cache, not a subclass's mode controller.
            TemporalAttention.reset(self)
            with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                axis = 0 if self.attention.batch_first else 1
                batch = x.unsqueeze(axis)
                y, _ = self.attention(batch, batch, batch, need_weights=False)
                y = y.squeeze(axis).detach()
            self._signature = signature
            self._last_policy = choice
            return AdaptiveAttentionFrame(y, n, n, True, choice)

        # Selective outputs can be stale even at unchanged input rows.
        transition_refresh = self._last_policy == "selective" and choice == "conservative"
        self.selective_queries = choice == "selective"
        result = super().forward(temporal, force_refresh=force_refresh or transition_refresh)
        self._last_policy = choice
        return AdaptiveAttentionFrame(result.features, result.query_rows,
                                      result.kv_rows, result.full_refresh, choice)

    def forward(self, temporal, *, force_refresh: bool = False) -> AdaptiveAttentionFrame:
        try:
            x, mask, signature = self._validate_input(temporal)
            choice = self.policy.choose(int(x.shape[0]), int(mask.sum().item()))
            return self._execute(temporal, x, signature, choice, force_refresh)
        except Exception:
            self.reset()
            raise
