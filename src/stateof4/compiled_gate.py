"""Opt-in graph-compiled native motion and cache-validity step."""
import math
from functools import lru_cache

from .torch_native import TorchTemporalGate, TorchGateResult


def _step(rows, previous, reference, target, remaining, age, dt,
          persistence, high_threshold, low_threshold, minimum_pixels,
          max_age, policy, force):
    import torch
    delta = (rows.to(torch.int16) - previous.to(torch.int16)).abs().amax(dim=1)
    high = (delta > high_threshold).flatten(1).sum(dim=1) >= minimum_pixels
    low = (delta > low_threshold).flatten(1).sum(dim=1) >= minimum_pixels
    new_target = torch.where(target, low, high)
    changed = new_target != target
    remaining = torch.where(changed, persistence, (remaining - dt).clamp_min(0.))
    age = age + dt
    if policy == "decoupled_exact":
        drift = (rows != reference).flatten(1).any(dim=1)
    else:
        diff = (rows.to(torch.int16) - reference.to(torch.int16)).abs().amax(dim=1)
        drift = (diff > high_threshold).flatten(1).sum(dim=1) >= minimum_pixels
    active = drift | (age >= max_age)
    if policy == "coupled":
        active = active | new_target | changed | (remaining > 0)
    if force:
        active = torch.ones_like(active)
    reference = torch.where(active.view(-1, 1, 1, 1), rows, reference)
    age = torch.where(active, 0., age)
    codes = new_target.to(torch.uint8) + 2 * (remaining > 0).to(torch.uint8)
    return new_target, remaining, age, reference, active, codes


@lru_cache(maxsize=1)
def _compiled_step():
    import torch
    if not hasattr(torch, "compile"):
        raise RuntimeError("CompiledTorchTemporalGate requires torch.compile")
    return torch.compile(_step, fullgraph=True, dynamic=False)


class CompiledTorchTemporalGate(TorchTemporalGate):
    """Experimental fixed-shape compiled step, identical gate decisions.

    The first non-cold update may compile GPU code, requiring a compatible
    local compiler. No silent fallback. Changing shapes or Python scalar
    settings (including dt_ms) may trigger recompilation.
    """

    def update(self, frame, dt_ms, *, force_refresh=False):
        if not math.isfinite(dt_ms) or dt_ms < 0:
            raise ValueError("dt_ms must be finite and nonnegative")
        if self._reference is None:
            return super().update(frame, dt_ms, force_refresh=force_refresh)
        with self._torch.no_grad():
            rows, layout = self._patches(frame)
            self._target, self._remaining, self._age, self._reference, active, codes = _compiled_step()(
                rows, self._previous, self._reference, self._target, self._remaining, self._age,
                float(dt_ms), self.persistence_ms, self.activation_threshold,
                self.deactivation_threshold, self._minimum_pixels, self.max_reuse_ms,
                self.refresh_policy, force_refresh)
            self._previous, self._layout = rows, layout
            return TorchGateResult(active.reshape(self.grid_shape), codes.reshape(self.grid_shape),
                                   self._remaining.reshape(self.grid_shape).clone(),
                                   self._age.reshape(self.grid_shape).clone())
