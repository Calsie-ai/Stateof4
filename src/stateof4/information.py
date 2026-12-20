"""Extract observed four-state transitions from temporal gate snapshots."""
from dataclasses import dataclass
import math
from typing import Iterable
from .gate import GateResult

Run = tuple[int, int]  # Half-open flattened row-major interval.
_STATES = ("0", "1", "0-", "1-")


def _runs(indices: Iterable[int]) -> tuple[Run, ...]:
    runs: list[Run] = []
    for index in indices:
        i = int(index)
        if runs and runs[-1][1] == i:
            runs[-1] = (runs[-1][0], i + 1)
        else:
            runs.append((i, i + 1))
    return tuple(runs)


@dataclass(frozen=True)
class TemporalEvent:
    """One group of patches with the same observed state transition and timing."""
    previous_state: str | None
    state: str
    patch_runs: tuple[Run, ...]
    previous_duration_ms: float | None
    remaining_ms: float

    @property
    def patch_count(self) -> int:
        return sum(end - start for start, end in self.patch_runs)

    def to_dict(self) -> dict:
        return {
            "from": self.previous_state, "to": self.state,
            "runs": [list(run) for run in self.patch_runs],
            "previous_duration_ms": self.previous_duration_ms,
            "remaining_ms": self.remaining_ms,
        }


@dataclass(frozen=True)
class FrameObservation:
    """Baseline or exact categorical state delta, plus a gate activity snapshot."""
    frame_index: int
    timestamp_ms: float
    grid_shape: tuple[int, int]
    events: tuple[TemporalEvent, ...]
    active_runs: tuple[Run, ...]

    @property
    def total_tokens(self) -> int:
        return self.grid_shape[0] * self.grid_shape[1]

    @property
    def active_tokens(self) -> int:
        return sum(end - start for start, end in self.active_runs)

    @property
    def reusable_tokens(self) -> int:
        return self.total_tokens - self.active_tokens

    @property
    def is_baseline(self) -> bool:
        return self.frame_index == 0

    def to_dict(self) -> dict:
        return {
            "frame": self.frame_index, "timestamp_ms": self.timestamp_ms,
            "grid_shape": list(self.grid_shape), "baseline": self.is_baseline,
            "active_runs": [list(run) for run in self.active_runs],
            "events": [e.to_dict() for e in self.events],
        }


class InformationExtractor:
    """Collect a full initial categorical snapshot and subsequent state deltas.

    Consume successive GateResult objects (or EncodedFrame.gate) from one
    stream in order. Times are caller-supplied nondecreasing milliseconds.
    No model, encoder, or network access is performed here. Reset together
    with the upstream gate when switching streams or after a gate reset.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self._previous = None
        self._since = None
        self._timestamp = None
        self._shape = None
        self._next_frame = 0

    def update(self, result: GateResult, timestamp_ms: float) -> FrameObservation:
        if not isinstance(result, GateResult):
            raise TypeError("result must be a GateResult; use encoded_frame.gate")
        if not math.isfinite(timestamp_ms) or timestamp_ms < 0:
            raise ValueError("timestamp_ms must be finite and nonnegative")
        timestamp_ms = float(timestamp_ms)
        if self._timestamp is not None and timestamp_ms < self._timestamp:
            raise ValueError("timestamps must be nondecreasing")
        # GateResult is NumPy-backed, but importing the package requires no NumPy.
        import numpy as np
        states = np.asarray(result.states)
        active = np.asarray(result.active_mask)
        remaining = np.asarray(result.remaining_ms)
        if (states.ndim != 2 or states.size == 0 or active.shape != states.shape
                or remaining.shape != states.shape or active.dtype != np.bool_
                or not np.isin(states, _STATES).all()
                or not np.isfinite(remaining).all() or (remaining < 0).any()):
            raise ValueError("invalid GateResult state, mask or timer arrays")
        shape = tuple(int(n) for n in states.shape)
        if self._shape is not None and shape != self._shape:
            raise ValueError("grid changed; reset extractor and gate")
        flat = states.ravel().copy()
        times = remaining.ravel()
        initial = self._previous is None
        changed = np.arange(flat.size) if initial else np.flatnonzero(flat != self._previous)
        since = np.full(flat.shape, timestamp_ms) if initial else self._since.copy()
        groups: dict[tuple, list[int]] = {}
        for i in changed:
            old = None if initial else str(self._previous[i])
            duration = None if initial else timestamp_ms - float(since[i])
            key = (old, str(flat[i]), duration, float(times[i]))
            groups.setdefault(key, []).append(int(i))
            since[i] = timestamp_ms
        events = tuple(TemporalEvent(old, new, _runs(indices), duration, left)
                       for (old, new, duration, left), indices in groups.items())
        observation = FrameObservation(self._next_frame, timestamp_ms, shape, events,
                                       _runs(np.flatnonzero(active.ravel())))
        self._previous, self._since = flat, since
        self._shape, self._timestamp = shape, timestamp_ms
        self._next_frame += 1
        return observation
