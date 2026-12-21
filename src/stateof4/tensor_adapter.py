"""Model-facing four-state tensors; no serialization or model downloads."""
from dataclasses import dataclass
from typing import Any, ClassVar

from .torch_adapter import EncodedFrame


@dataclass(frozen=True)
class TemporalTensor:
    """One row-major patch sequence, with aligned temporal metadata.

    Features are shared with the EncodedFrame snapshot (not the encoder cache).
    Treat all tensors as read-only. State codes are categorical, not ordinal.
    """
    features: Any                 # [N,D], original floating dtype
    state_codes: Any              # [N], uint8
    remaining_ms: Any             # [N], float64
    cache_age_ms: Any             # [N], float64
    active_mask: Any              # [N], bool
    grid_shape: tuple[int, int]

    STATE_CODES: ClassVar[tuple[str, ...]] = ("0", "1", "0-", "1-")

    def active_rows(self):
        """Return (row indices, feature rows) for a compatible selective layer."""
        indices = self.active_mask.nonzero(as_tuple=True)[0]
        return indices, self.features.index_select(0, indices)

    def augmented(self, *, dtype=None):
        """Return [N,D+7]: features, four one-hot states, two times (s), mask.

        Intended for custom/trained layers with the expanded input dimension,
        not as a drop-in replacement for pretrained embeddings. Conversion to
        a floating dtype may reduce timing precision.
        """
        import torch

        dtype = self.features.dtype if dtype is None else dtype
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("augmented dtype must be floating point")
        states = torch.nn.functional.one_hot(self.state_codes.long(), num_classes=4)
        return torch.cat((
            self.features.to(dtype=dtype),
            states.to(dtype=dtype),
            (self.remaining_ms / 1000).to(dtype=dtype).unsqueeze(1),
            (self.cache_age_ms / 1000).to(dtype=dtype).unsqueeze(1),
            self.active_mask.to(dtype=dtype).unsqueeze(1),
        ), dim=1)


class TensorAdapter:
    """Expose an EncodedFrame directly to PyTorch models without JSON."""

    @staticmethod
    def prepare(encoded: EncodedFrame) -> TemporalTensor:
        import numpy as np
        try:
            import torch
        except ImportError as exc:
            raise ImportError('TensorAdapter requires PyTorch: pip install "stateof4[torch]"') from exc

        if not isinstance(encoded, EncodedFrame):
            raise TypeError("encoded must be an EncodedFrame")
        features = encoded.features
        gate = encoded.gate
        if (not isinstance(features, torch.Tensor) or features.ndim != 2
                or not features.is_floating_point() or features.shape[1] == 0):
            raise ValueError("features must be a floating tensor of shape (N,D)")
        shape = gate.active_mask.shape
        if (len(shape) != 2 or gate.active_mask.size != features.shape[0]
                or not features.shape[0]
                or any(a.shape != shape for a in
                       (gate.states, gate.remaining_ms, gate.cache_age_ms))):
            raise ValueError("gate grids must match the row-major feature count")
        codes = np.full(shape, 255, dtype=np.uint8)
        for code, state in enumerate(TemporalTensor.STATE_CODES):
            codes[gate.states == state] = code
        if np.any(codes == 255):
            raise ValueError("unknown temporal state")
        for times in (gate.remaining_ms, gate.cache_age_ms):
            if not np.isfinite(times).all() or (times < 0).any():
                raise ValueError("temporal metadata must be finite and nonnegative")

        def aligned(array, dtype):
            # Gate snapshots are read-only; copy before crossing into PyTorch.
            return torch.from_numpy(np.asarray(array).ravel().copy()).to(
                device=features.device, dtype=dtype)

        return TemporalTensor(
            features=features,
            state_codes=aligned(codes, torch.uint8),
            remaining_ms=aligned(gate.remaining_ms, torch.float64),
            cache_age_ms=aligned(gate.cache_age_ms, torch.float64),
            active_mask=aligned(gate.active_mask, torch.bool),
            grid_shape=tuple(shape),
        )
