"""Model-independent spatial patch gate for uint8 video frames.

This module does not execute a model or guarantee that a cached feature is exact.
NumPy is imported when constructing a gate, keeping the base package lightweight.
"""
from dataclasses import dataclass
import math
from typing import Any

@dataclass(frozen=True)
class GateResult:
    """Snapshot of patch decisions in row-major (grid height, grid width) order."""
    active_mask: Any
    states: Any
    remaining_ms: Any
    cache_age_ms: Any

    @property
    def total_tokens(self) -> int:
        return int(self.active_mask.size)

    @property
    def active_tokens(self) -> int:
        return int(self.active_mask.sum())

    @property
    def reusable_tokens(self) -> int:
        return self.total_tokens - self.active_tokens

    @property
    def pruning_ratio(self) -> float:
        """Fraction eligible for reuse, not measured model computation saved."""
        return self.reusable_tokens / self.total_tokens

    @property
    def active_indices(self):
        """Flat indices (row-major) of patches scheduled for recomputation."""
        return self.active_mask.ravel().nonzero()[0]


class TemporalGate:
    """Stateful four-state temporal patch gating, independent of model architecture.

    Each patch tracks motion onset (1-), settling activity (1), motion offset
    (0-), or settled inactivity (0). Changing patches, pending patches,
    cache-reference differences and overdue refreshes schedule recomputation
    by default. Decoupled policies advance the same motion states independently
    of cache refresh: 'decoupled' uses reference drift and age, while
    'decoupled_exact' refreshes on any pixel difference from the reference.

    The caller MUST refresh the cache for all active patches before the next
    update. If refresh fails, reset the gate and discard the model cache.
    """
    def __init__(
        self,
        resolution: int | tuple[int, int] = 518,
        patch_size: int = 14,
        persistence_ms: float = 250.0,
        *,
        activation_threshold: float = 18.0,
        deactivation_threshold: float = 9.0,
        min_activity_fraction: float = 0.06,
        max_reuse_ms: float = 1000.0,
        refresh_policy: str = "coupled",
    ):
        if isinstance(resolution, int):
            resolution = (resolution, resolution)
        if (not isinstance(resolution, tuple) or len(resolution) != 2
                or any(not isinstance(n, int) or n <= 0 for n in resolution)):
            raise ValueError("resolution must be a positive integer or (height, width)")
        if not isinstance(patch_size, int) or patch_size <= 0:
            raise ValueError("patch_size must be a positive integer")
        if any(n % patch_size for n in resolution):
            raise ValueError("resolution must be divisible by patch_size")
        for name, value in (("persistence_ms", persistence_ms), ("max_reuse_ms", max_reuse_ms),
                            ("activation_threshold", activation_threshold),
                            ("deactivation_threshold", deactivation_threshold),
                            ("min_activity_fraction", min_activity_fraction)):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if persistence_ms < 0 or max_reuse_ms <= 0:
            raise ValueError("persistence_ms must be nonnegative and max_reuse_ms positive")
        if not 0 <= deactivation_threshold < activation_threshold <= 255:
            raise ValueError("thresholds must satisfy 0 <= low < high <= 255")
        if not 0 < min_activity_fraction <= 1:
            raise ValueError("min_activity_fraction must be in (0, 1]")
        if refresh_policy not in ("coupled", "decoupled", "decoupled_exact"):
            raise ValueError("refresh_policy must be coupled, decoupled or decoupled_exact")
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError('TemporalGate requires NumPy: pip install "stateof4[gate]"') from exc
        self._np = np
        self.resolution = resolution
        self.patch_size = patch_size
        self.grid_shape = tuple(n // patch_size for n in resolution)
        self.persistence_ms = float(persistence_ms)
        self.activation_threshold = float(activation_threshold)
        self.deactivation_threshold = float(deactivation_threshold)
        self.min_activity_fraction = float(min_activity_fraction)
        self.max_reuse_ms = float(max_reuse_ms)
        self.refresh_policy = refresh_policy
        self.reset()

    def reset(self):
        """Invalidate the reference; next update marks every patch active."""
        self._previous = self._reference = None
        self._target = self._remaining = self._age = None

    def _density(self, a, b, threshold):
        np = self._np
        delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
        if delta.ndim == 3:
            delta = delta.max(axis=2)
        h, w = self.grid_shape
        p = self.patch_size
        return (delta > threshold).reshape(h, p, w, p).mean(axis=(1, 3))

    def update(self, frame, dt_ms: float, *, force_refresh: bool = False) -> GateResult:
        """Schedule patch updates from a grayscale or RGB uint8 NumPy frame.

        dt_ms is elapsed time since the previous observation, zero allowed.
        force_refresh marks all patches active (e.g., on a scene cut).
        The frame must already be resized and spatially registered.
        """
        np = self._np
        if not math.isfinite(dt_ms) or dt_ms < 0:
            raise ValueError("dt_ms must be finite and nonnegative")
        frame = np.asarray(frame)
        if (frame.dtype != np.uint8 or frame.shape[:2] != self.resolution
                or not (frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 3))):
            raise ValueError("frame must be uint8 with shape (H,W) or (H,W,3) matching resolution")
        if self._previous is not None and frame.shape != self._previous.shape:
            raise ValueError("frame channel layout changed; call reset() first")
        shape = self.grid_shape
        if self._reference is None:
            self._target = np.zeros(shape, dtype=bool)
            self._remaining = np.zeros(shape, dtype=np.float64)
            self._age = np.zeros(shape, dtype=np.float64)
            self._reference = frame.copy()
            active = np.ones(shape, dtype=bool)
        else:
            high = self._density(frame, self._previous, self.activation_threshold) >= self.min_activity_fraction
            low = self._density(frame, self._previous, self.deactivation_threshold) >= self.min_activity_fraction
            target = np.where(self._target, low, high)
            changed = target != self._target
            self._remaining = np.where(changed, self.persistence_ms, np.maximum(0, self._remaining - dt_ms))
            self._target = target
            self._age += dt_ms
            # Temporal states depend only on consecutive observations. Cache
            # validity depends on the last *refreshed* pixels, not the state.
            overdue = self._age >= self.max_reuse_ms
            if self.refresh_policy == "decoupled_exact":
                difference = frame != self._reference
                if difference.ndim == 3:
                    difference = difference.any(axis=2)
                h, w = shape
                p = self.patch_size
                drift = difference.reshape(h, p, w, p).any(axis=(1, 3))
            else:
                drift = self._density(frame, self._reference, self.activation_threshold) >= self.min_activity_fraction
            active = drift | overdue
            if self.refresh_policy == "coupled":
                active = active | target | changed | (self._remaining > 0)
            if force_refresh:
                active[:] = True
            p = self.patch_size
            pixels = np.repeat(np.repeat(active, p, axis=0), p, axis=1)
            self._reference[pixels] = frame[pixels]
            self._age[active] = 0.0
        self._previous = frame.copy()
        states = np.where(self._target, np.where(self._remaining > 0, "1-", "1"),
                          np.where(self._remaining > 0, "0-", "0"))
        arrays = (active.copy(), states, self._remaining.copy(), self._age.copy())
        for array in arrays:
            array.setflags(write=False)
        return GateResult(*arrays)
