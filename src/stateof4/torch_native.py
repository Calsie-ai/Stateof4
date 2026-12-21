"""Device-resident four-state gating and patch-local feature encoding.

Optional PyTorch implementation. No device work occurs at import.
"""
from dataclasses import dataclass
import math
from typing import Any

from .gate import TemporalGate
from .tensor_adapter import TemporalTensor
from .torch_adapter import TorchPatchEncoder


@dataclass(frozen=True)
class TorchGateResult:
    """Row-major [grid_h, grid_w] device tensors; treat snapshots as read-only."""
    active_mask: Any
    state_codes: Any
    remaining_ms: Any
    cache_age_ms: Any

    @property
    def total_tokens(self):
        return self.active_mask.numel()

    @property
    def active_tokens(self):
        # Reporting a Python integer synchronizes a CUDA device.
        return int(self.active_mask.sum().item())

    @property
    def reusable_tokens(self):
        return self.total_tokens - self.active_tokens

    @property
    def active_indices(self):
        return self.active_mask.reshape(-1).nonzero(as_tuple=True)[0]


class TorchTemporalGate(TemporalGate):
    """Same temporal-state rules as TemporalGate, using PyTorch tensors.

    Accepts an already device-resident HWC RGB or HW grayscale uint8 tensor.
    The base constructor supplies identical validated settings. All per-frame
    state/refresh calculations and cached pixels are tensor operations.
    No CPU conversion or scalar extraction occurs during update().
    """

    def __init__(self, *args, device=None, **kwargs):
        try:
            import torch
        except ImportError as exc:
            raise ImportError('TorchTemporalGate requires PyTorch: pip install "stateof4[torch]"') from exc
        self._torch = torch
        self.device = None if device is None else torch.device(device)
        super().__init__(*args, **kwargs)
        area = self.patch_size ** 2
        # Equivalent to NumPy's count/area >= min_activity_fraction.
        count = math.ceil(self.min_activity_fraction * area)
        while count > 0 and (count - 1) / area >= self.min_activity_fraction:
            count -= 1
        while count / area < self.min_activity_fraction:
            count += 1
        self._minimum_pixels = count
        self._layout = None

    def reset(self):
        super().reset()
        self._layout = None

    def _patches(self, frame):
        torch = self._torch
        if (not isinstance(frame, torch.Tensor) or frame.dtype != torch.uint8
                or tuple(frame.shape[:2]) != self.resolution
                or not (frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 3))):
            raise ValueError("frame must be a uint8 torch tensor HW or HWC RGB matching resolution")
        if self.device is not None and (
                frame.device.type != self.device.type
                or (self.device.index is not None and frame.device.index != self.device.index)):
            raise ValueError("frame must already be on the configured device")
        layout = (tuple(frame.shape), frame.device)
        if self._layout is not None and self._layout != layout:
            raise ValueError("frame shape or device changed; reset first")
        h, w = self.grid_shape
        p = self.patch_size
        image = frame.unsqueeze(-1) if frame.ndim == 2 else frame
        # Independent snapshot; input can safely be overwritten by the caller.
        rows = image.reshape(h, p, w, p, image.shape[-1]).permute(
            0, 2, 4, 1, 3).contiguous().view(h * w, image.shape[-1], p, p)
        if rows.untyped_storage().data_ptr() == frame.untyped_storage().data_ptr():
            rows = rows.clone()
        return rows, layout

    def _changed_pixels(self, difference, threshold):
        return (difference > threshold).flatten(1).sum(dim=1) >= self._minimum_pixels

    def _refresh_reference(self, rows, dt_ms, force_refresh, required=None):
        # Shared by the matched binary reference and four-state gate.
        torch = self._torch
        age = self._age + dt_ms
        if self.refresh_policy == "decoupled_exact":
            drift = (rows != self._reference).flatten(1).any(dim=1)
        else:
            ref_delta = (rows.to(torch.int16) - self._reference.to(torch.int16)).abs().amax(dim=1)
            drift = self._changed_pixels(ref_delta, self.activation_threshold)
        active = drift | (age >= self.max_reuse_ms)
        if required is not None:
            active = active | required
        if force_refresh:
            active = torch.ones_like(active)
        self._reference = torch.where(active.view(-1, 1, 1, 1), rows, self._reference)
        self._age = torch.where(active, 0., age)
        return active

    def update(self, frame, dt_ms: float, *, force_refresh: bool = False) -> TorchGateResult:
        torch = self._torch
        if not math.isfinite(dt_ms) or dt_ms < 0:
            raise ValueError("dt_ms must be finite and nonnegative")
        with torch.no_grad():
            rows, layout = self._patches(frame)
            n = rows.shape[0]
            if self._reference is None:
                self._target = torch.zeros(n, dtype=torch.bool, device=rows.device)
                self._remaining = torch.zeros(n, dtype=torch.float64, device=rows.device)
                self._age = torch.zeros_like(self._remaining)
                self._reference = rows
                active = torch.ones(n, dtype=torch.bool, device=rows.device)
            else:
                delta = (rows.to(torch.int16) - self._previous.to(torch.int16)).abs().amax(dim=1)
                high = self._changed_pixels(delta, self.activation_threshold)
                low = self._changed_pixels(delta, self.deactivation_threshold)
                target = torch.where(self._target, low, high)
                changed = target != self._target
                self._remaining = torch.where(changed, self.persistence_ms,
                                             (self._remaining - dt_ms).clamp_min(0.))
                self._target = target
                required = (target | changed | (self._remaining > 0)
                            if self.refresh_policy == "coupled" else None)
                active = self._refresh_reference(rows, dt_ms, force_refresh, required)
            self._previous = rows
            self._layout = layout
            codes = self._target.to(torch.uint8) + 2 * (self._remaining > 0).to(torch.uint8)
            # Timer snapshots remain independent of subsequent updates.
            return TorchGateResult(active.reshape(self.grid_shape), codes.reshape(self.grid_shape),
                self._remaining.reshape(self.grid_shape).clone(), self._age.reshape(self.grid_shape).clone())


class TorchBinaryReferenceGate(TorchTemporalGate):
    """Matched benchmark control: refresh from reference pixels and age only.

    No motion state or transition countdown is calculated. Dummy zero state
    and timer tensors exist solely to fit the native encoder interface;
    they do not describe actual temporal semantics. This is a research
    comparison control, not a replacement for four-state extraction.
    """

    def __init__(self, *args, refresh_policy="decoupled", **kwargs):
        if refresh_policy not in ("decoupled", "decoupled_exact"):
            raise ValueError("binary reference supports decoupled or decoupled_exact only")
        super().__init__(*args, refresh_policy=refresh_policy, **kwargs)

    def reset(self):
        super().reset()
        self._binary_codes = self._binary_remaining = None

    def update(self, frame, dt_ms: float, *, force_refresh: bool = False) -> TorchGateResult:
        torch = self._torch
        if not math.isfinite(dt_ms) or dt_ms < 0:
            raise ValueError("dt_ms must be finite and nonnegative")
        with torch.no_grad():
            rows, layout = self._patches(frame)
            n = rows.shape[0]
            if self._reference is None:
                self._reference = rows
                self._age = torch.zeros(n, dtype=torch.float64, device=rows.device)
                self._binary_codes = torch.zeros(self.grid_shape, dtype=torch.uint8, device=rows.device)
                self._binary_remaining = torch.zeros(self.grid_shape, dtype=torch.float64, device=rows.device)
                active = torch.ones(n, dtype=torch.bool, device=rows.device)
            else:
                active = self._refresh_reference(rows, dt_ms, force_refresh)
            # Needed by the shared native patch encoder.
            self._previous = rows
            self._layout = layout
            return TorchGateResult(active.reshape(self.grid_shape), self._binary_codes,
                self._binary_remaining, self._age.reshape(self.grid_shape).clone())


class TorchNativePatchEncoder(TorchPatchEncoder):
    """Device-native patch encoder returning TemporalTensor directly.

    Uses the existing eval-mode patch encoder contract. Dynamic nonzero()
    for active rows can synchronize on CUDA; this is not a fused kernel.
    Returned feature snapshots remain independent of future cache updates.
    """

    def __init__(self, encoder, gate, **kwargs):
        if not isinstance(gate, TorchTemporalGate):
            raise TypeError("gate must be TorchTemporalGate")
        super().__init__(encoder, gate, **kwargs)

    def reset(self):
        super().reset()
        self.last_computed_tokens = 0

    def encode(self, frame, dt_ms: float, *, force_refresh: bool = False) -> TemporalTensor:
        torch = self._torch
        try:
            if any(module.training for module in self.encoder.modules()):
                raise ValueError("encoder and all submodules must be in eval mode")
            if not isinstance(frame, torch.Tensor) or (
                frame.device.type != self.device.type or
                (self.device.index is not None and frame.device.index != self.device.index)):
                raise ValueError("frame must already be on the encoder device")
            with torch.no_grad():
                cold = self._cache is None
                decision = self.gate.update(frame, dt_ms, force_refresh=cold or force_refresh)
                n = decision.total_tokens
                if cold or force_refresh:
                    selected = torch.arange(n, device=frame.device)
                else:
                    selected = decision.active_indices
                count = selected.numel()
                if count:
                    batch = self.gate._previous.index_select(0, selected).to(dtype=self.dtype) / 255.
                    if self.preprocess is not None:
                        batch = self.preprocess(batch)
                        if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] != count:
                            raise ValueError("preprocess must retain patch row count and return NCHW tensor")
                    values = self.encoder(batch)
                    if (not isinstance(values, torch.Tensor) or values.ndim != 2
                            or values.shape[0] != count or values.shape[1] == 0
                            or values.device != frame.device or not values.is_floating_point()):
                        raise ValueError("encoder must return device-resident floating [N,D] features")
                    if cold:
                        self._cache = values.detach().clone()
                    else:
                        if (self._cache.shape != (n, values.shape[1])
                                or self._cache.dtype != values.dtype
                                or self._cache.device != values.device):
                            raise ValueError("encoder output changed; reset before changing configuration")
                        self._cache.index_copy_(0, selected, values.detach())
                self.last_computed_tokens = count
                return TemporalTensor(self._cache.clone().detach(), decision.state_codes.reshape(-1),
                    decision.remaining_ms.reshape(-1), decision.cache_age_ms.reshape(-1),
                    decision.active_mask.reshape(-1), self.gate.grid_shape)
        except Exception:
            self.reset()
            raise
