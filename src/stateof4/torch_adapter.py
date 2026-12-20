"""Experimental selective patch-local PyTorch encoding with temporal reuse.

This adapter does not skip transformer attention or alter sequence length. It is
appropriate for independent patch encoders (e.g. nonoverlapping ViT projection).
"""
from dataclasses import dataclass
from typing import Any
from .gate import TemporalGate, GateResult


@dataclass(frozen=True)
class EncodedFrame:
    """Reconstructed row-major feature sequence and actual encoder row counts."""
    features: Any
    gate: GateResult

    @property
    def computed_tokens(self) -> int:
        return self.gate.active_tokens

    @property
    def reused_tokens(self) -> int:
        return self.gate.reusable_tokens

    @property
    def total_tokens(self) -> int:
        return self.gate.total_tokens


class TorchPatchEncoder:
    """Run a patch-independent, eval-mode torch.nn.Module only on active patches.

    Inputs are registered HWC RGB or HW grayscale uint8 frames. Selected patches
    become NCHW floating tensors scaled to [0,1]. Optional preprocess must be
    deterministic and patch-local; encoder must return a tensor of shape (N,D).
    The adapter owns one gate and one cache for a single video stream. Reset if
    model weights, preprocessing, device, dtype or stream change.
    """

    def __init__(self, encoder, gate: TemporalGate, *, device=None, dtype=None, preprocess=None):
        try:
            import torch
        except ImportError as exc:
            raise ImportError('TorchPatchEncoder requires PyTorch: pip install "stateof4[torch]"') from exc
        if not isinstance(encoder, torch.nn.Module):
            raise TypeError("encoder must be a torch.nn.Module")
        if not isinstance(gate, TemporalGate):
            raise TypeError("gate must be a TemporalGate")
        if preprocess is not None and not callable(preprocess):
            raise TypeError("preprocess must be callable")
        self._torch = torch
        self.encoder = encoder
        self.gate = gate
        self.preprocess = preprocess
        sample = next(iter(encoder.parameters()), None)
        if sample is None:
            sample = next(iter(encoder.buffers()), None)
        self.device = torch.device(device) if device is not None else (sample.device if sample is not None else torch.device("cpu"))
        self.dtype = dtype if dtype is not None else (sample.dtype if sample is not None and sample.is_floating_point() else torch.float32)
        if not torch.empty((), dtype=self.dtype).is_floating_point():
            raise ValueError("dtype must be floating point")
        self.reset()

    @classmethod
    def from_conv2d(cls, projection, gate: TemporalGate, **kwargs):
        """Wrap a nonoverlapping Conv2d patch projection, with no position tokens.

        The caller must supply the same input normalization as the original
        projection via preprocess, if any. Downstream position embeddings,
        special tokens and transformer blocks remain the caller's responsibility.
        """
        try:
            import torch
        except ImportError as exc:
            raise ImportError('TorchPatchEncoder requires PyTorch: pip install "stateof4[torch]"') from exc
        if not isinstance(projection, torch.nn.Conv2d):
            raise TypeError("projection must be torch.nn.Conv2d")
        p = gate.patch_size
        if (projection.kernel_size != (p, p) or projection.stride != (p, p)
                or projection.padding != (0, 0) or projection.dilation != (1, 1)):
            raise ValueError("projection must be nonoverlapping: kernel=stride=patch_size, zero padding, dilation=1")
        if projection.training:
            raise ValueError("call projection.eval() before constructing the adapter")
        return cls(torch.nn.Sequential(projection, torch.nn.Flatten(start_dim=1)).eval(), gate, **kwargs)

    def reset(self):
        """Clear both gate reference and feature cache."""
        self.gate.reset()
        self._cache = None

    def encode(self, frame, dt_ms: float, *, force_refresh: bool = False) -> EncodedFrame:
        """Encode active patches; return a detached independent full feature snapshot."""
        torch = self._torch
        np = self.gate._np
        try:
            if any(module.training for module in self.encoder.modules()):
                raise ValueError("encoder and all submodules must be in eval mode")
            frame = np.asarray(frame)
            decision = self.gate.update(frame, dt_ms, force_refresh=force_refresh)
            selected = decision.active_indices
            with torch.no_grad():
                if len(selected):
                    gh, gw = self.gate.grid_shape
                    p = self.gate.patch_size
                    image = frame[..., None] if frame.ndim == 2 else frame
                    channels = image.shape[-1]
                    # View the grid, then gather only selected patches before transfer.
                    grid = image.reshape(gh, p, gw, p, channels).transpose(0, 2, 4, 1, 3)
                    rows, cols = np.divmod(selected, gw)
                    patch_batch = np.ascontiguousarray(grid[rows, cols])
                    batch = torch.from_numpy(patch_batch).to(device=self.device, dtype=self.dtype) / 255.0
                    if self.preprocess is not None:
                        batch = self.preprocess(batch)
                        if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] != len(selected):
                            raise ValueError("preprocess must return a patch batch with the same row count")
                    values = self.encoder(batch)
                    if (not isinstance(values, torch.Tensor) or values.ndim != 2
                            or values.shape[0] != len(selected) or values.shape[1] == 0):
                        raise ValueError("encoder must return a tensor with shape (N,D)")
                    if self._cache is None:
                        if len(selected) != decision.total_tokens:
                            raise RuntimeError("cache cold start did not schedule all patches; reset both gate and adapter")
                        self._cache = torch.empty((decision.total_tokens, values.shape[1]),
                                                  device=values.device, dtype=values.dtype)
                    elif (self._cache.shape[1] != values.shape[1] or self._cache.device != values.device
                          or self._cache.dtype != values.dtype):
                        raise ValueError("encoder output changed; reset and keep model configuration fixed")
                    indices = torch.as_tensor(selected, device=values.device, dtype=torch.long)
                    self._cache.index_copy_(0, indices, values.detach())
                if self._cache is None:
                    raise RuntimeError("cache missing; reset the adapter")
                return EncodedFrame(self._cache.clone().detach(), decision)
        except Exception:
            # Gate.update advances its reference optimistically; invalidate on errors.
            self.reset()
            raise
