"""Feature-space four-state selection for event-driven Transformer gates.

Independent of upstream Eventful Transformer imports. The caller observes
each gate input, including cold frames, and supplies reference error when
selecting. The reference remains owned by the Transformer gate.
"""
import math


class FourStateTokenPolicy:
    """Track motion persistence separately from accumulated reference error.

    Codes 0,1,2,3 represent 0,1,0-,1-. Threshold multipliers are in that
    order. All ones is an equal-decision overhead control.
    """

    def __init__(self, threshold=.1, *, persistence_ms=250., motion_threshold=None,
                 multipliers=(1.5, 1., 1.25, .75)):
        import torch
        self._torch = torch
        self.threshold = float(threshold)
        self.persistence_ms = float(persistence_ms)
        self.motion_threshold = float(threshold if motion_threshold is None else motion_threshold)
        self.multipliers = tuple(float(x) for x in multipliers)
        if (not math.isfinite(self.threshold) or self.threshold < 0
                or not math.isfinite(self.persistence_ms) or self.persistence_ms < 0
                or not math.isfinite(self.motion_threshold) or self.motion_threshold < 0
                or len(self.multipliers) != 4
                or any(not math.isfinite(x) or x <= 0 for x in self.multipliers)):
            raise ValueError("finite nonnegative thresholds/time and four positive multipliers required")
        self.reset()

    def reset(self):
        self.previous = self.target = self.remaining_ms = self.state_codes = self._thresholds = None

    def observe(self, features, dt_ms):
        torch = self._torch
        if (features.ndim != 3 or features.shape[0] != 1 or not features.is_floating_point()
                or not math.isfinite(dt_ms) or dt_ms < 0):
            raise ValueError("expected floating [1,N,D] features and finite nonnegative elapsed time")
        with torch.no_grad():
            if self.previous is None:
                self.target = torch.zeros_like(features[..., 0], dtype=torch.bool)
                self.remaining_ms = torch.zeros_like(features[..., 0], dtype=torch.float64)
                self._thresholds = features.new_tensor(self.multipliers) * self.threshold
            else:
                if (features.shape != self.previous.shape or features.device != self.previous.device
                        or features.dtype != self.previous.dtype):
                    raise ValueError("feature stream changed; reset first")
                motion = torch.linalg.vector_norm(features - self.previous, dim=-1)
                target = torch.where(self.target, motion > self.motion_threshold * .5,
                                     motion > self.motion_threshold)
                self.remaining_ms = torch.where(target != self.target, self.persistence_ms,
                                                (self.remaining_ms - dt_ms).clamp_min(0))
                self.target = target
            self.state_codes = self.target.to(torch.uint8) + 2 * (self.remaining_ms > 0).to(torch.uint8)
            # Upstream gates/buffers can mutate inputs; snapshot independently.
            self.previous = features.detach().clone()

    def select(self, error):
        """Select [1,M] row indices from the gate's accumulated reference error."""
        torch = self._torch
        if self.previous is None or error.shape != self.previous.shape:
            raise ValueError("observe matching features before selecting")
        with torch.no_grad():
            norm = torch.linalg.vector_norm(error, dim=-1)
            thresholds = self._thresholds[self.state_codes.long()]
            return (norm > thresholds).nonzero()[:, -1].reshape(1, -1)


class SharedFourStateTokenPolicy(FourStateTokenPolicy):
    """One aligned stream of states, many independent reference-error gates.

    Observe once per frame, e.g. at the first block's normalized input.
    Gates may use different feature values but must retain the same token
    ordering and feature layout. Each gate supplies its own reference
    error; a shared state does not imply identical refresh decisions.
    """

    def reset(self):
        super().reset()
        self.row_thresholds = None

    def observe(self, features, dt_ms):
        super().observe(features, dt_ms)
        with self._torch.no_grad():
            self.row_thresholds = self._thresholds[self.state_codes.long()]

    def select(self, error):
        if (self.previous is None or error.shape != self.previous.shape
                or error.device != self.previous.device or error.dtype != self.previous.dtype):
            raise ValueError("shared gate requires aligned feature layout")
        with self._torch.no_grad():
            norm = self._torch.linalg.vector_norm(error, dim=-1)
            return (norm > self.row_thresholds).nonzero()[:, -1].reshape(1, -1)
