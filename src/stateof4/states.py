"""Reference countdown semantics; independent of the vision gate."""
from dataclasses import dataclass
from enum import Enum
import math
from itertools import product
from typing import Callable

class State(str, Enum):
    ZERO = "0"
    ONE = "1"
    ZERO_PENDING = "0-"
    ONE_PENDING = "1-"

@dataclass(frozen=True)
class TemporalState:
    """A target bit and nonnegative remaining settling time in milliseconds."""
    target: int
    remaining_ms: float = 0.0

    def __post_init__(self):
        if self.target not in (0, 1):
            raise ValueError("target must be 0 or 1")
        if not math.isfinite(self.remaining_ms) or self.remaining_ms < 0:
            raise ValueError("remaining_ms must be finite and nonnegative")

    @property
    def state(self) -> State:
        if self.remaining_ms > 0:
            return State.ONE_PENDING if self.target else State.ZERO_PENDING
        return State.ONE if self.target else State.ZERO

    def advance(self, elapsed_ms: float) -> "TemporalState":
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("elapsed_ms must be finite and nonnegative")
        return TemporalState(self.target, max(0.0, self.remaining_ms - elapsed_ms))

    @property
    def possible_bits(self) -> tuple[int, ...]:
        return (0, 1) if self.remaining_ms > 0 else (self.target,)


def _binary(a: TemporalState, b: TemporalState, op: Callable[[int, int], int]) -> TemporalState:
    # If a settled input determines the output, return immediately.
    # Otherwise use a conservative upper bound on the input settling time.
    outcomes = {op(x, y) for x, y in product(a.possible_bits, b.possible_bits)}
    target = op(a.target, b.target)
    return TemporalState(target, 0.0 if len(outcomes) == 1 else max(a.remaining_ms, b.remaining_ms))


def AND(a: TemporalState, b: TemporalState) -> TemporalState:
    return _binary(a, b, lambda x, y: x & y)


def OR(a: TemporalState, b: TemporalState) -> TemporalState:
    return _binary(a, b, lambda x, y: x | y)


def XOR(a: TemporalState, b: TemporalState) -> TemporalState:
    return _binary(a, b, lambda x, y: x ^ y)


def NOT(a: TemporalState) -> TemporalState:
    return TemporalState(1 - a.target, a.remaining_ms)
