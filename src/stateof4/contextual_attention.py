"""Experimental changed-key softmax repair and contextual output gating.

For a fixed query, replace the contributions of changed keys/values in a
cached shifted softmax numerator and denominator. Recompute changed queries
against the entire updated key set. No attention weights matrix is cached.
"""
from dataclasses import dataclass
import math
from typing import Any

from .temporal_attention import AttentionFrame, TemporalAttention


@dataclass(frozen=True)
class ContextualAttentionFrame(AttentionFrame):
    score_pairs: int
    repaired_rows: int
    output_rows: int
    context_state_codes: Any
    context_remaining_ms: Any

    @property
    def attention_pairs(self):
        return self.score_pairs

    @property
    def reused_output_rows(self):
        return self.total_tokens - self.output_rows

    @property
    def policy(self):
        return "context_full" if self.full_refresh else "context_repair"


class ContextualTemporalAttention(TemporalAttention):
    """Repair unchanged-query context when keys/values change.

    Default output_tolerance=0 publishes any changed pre-projection context.
    Positive tolerance allows approximate reuse of final output rows if all
    elements of the updated context are within tolerance of the last
    published context (and the input patch did not refresh). The contextual
    state tracks consecutive context changes, independently of publication.

    Shifted softmax accumulators are float32 (float64 for float64 features).
    Periodic/full refresh and cancellation checks reduce floating-point
    drift, but do not provide a rigorous end-to-end numerical error bound.
    The explicit score kernels may be slower than native fused attention.
    """

    def __init__(self, attention, *, output_tolerance=0., persistence_ms=100.,
                 max_reuse_steps=8, max_repair_fraction=.5):
        if not math.isfinite(output_tolerance) or output_tolerance < 0:
            raise ValueError("output_tolerance must be finite and nonnegative")
        if not math.isfinite(persistence_ms) or persistence_ms < 0:
            raise ValueError("persistence_ms must be finite and nonnegative")
        if not math.isfinite(max_repair_fraction) or not 0 < max_repair_fraction <= .5:
            raise ValueError("max_repair_fraction must be in (0, .5]")
        self.output_tolerance = float(output_tolerance)
        self.persistence_ms = float(persistence_ms)
        self.max_repair_fraction = float(max_repair_fraction)
        super().__init__(attention, max_reuse_steps=max_reuse_steps)

    def reset(self):
        super().reset()
        self._queries = self._shift = self._mass = self._numerator = None
        self._context = self._published_context = None
        self._context_target = self._context_remaining = None

    def _project(self, rows, work_dtype):
        torch = self._torch
        module = self.attention
        values = torch.nn.functional.linear(rows, module.in_proj_weight, module.in_proj_bias)
        h = module.num_heads
        hd = module.embed_dim // h
        return tuple(t.reshape(-1, h, hd).transpose(0, 1).contiguous().to(work_dtype)
                     for t in values.chunk(3, dim=-1))

    def _scores(self, q, k):
        return self._torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1])

    def _statistics(self, q, k, v):
        scores = self._scores(q, k)
        shift = scores.amax(dim=-1, keepdim=True)
        weights = (scores - shift).exp()
        mass = weights.sum(dim=-1, keepdim=True)
        numerator = self._torch.bmm(weights, v)
        return shift, mass, numerator

    def __call__(self, temporal, dt_ms=0., *, force_refresh=False):
        return self.forward(temporal, dt_ms, force_refresh=force_refresh)

    def forward(self, temporal, dt_ms=0., *, force_refresh=False):
        torch = self._torch
        try:
            if not math.isfinite(dt_ms) or dt_ms < 0:
                raise ValueError("dt_ms must be finite and nonnegative")
            x, mask, signature = self._validate_input(temporal)
            n, d = x.shape
            work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                full = self._output is None or force_refresh or self._steps + 1 >= self.max_reuse_steps
                active = None if full else mask.nonzero(as_tuple=True)[0]
                a = n if full else active.numel()
                if not full and a >= n * self.max_repair_fraction:
                    full = True
                score_pairs = projected = repaired = 0
                if not full and a:
                    inactive = (~mask).nonzero(as_tuple=True)[0]
                    q_new, k_new, v_new = self._project(x.index_select(0, active), work_dtype)
                    projected += a
                    q_old = self._queries.index_select(1, inactive)
                    old_k = self._keys.index_select(1, active)
                    old_v = self._values.index_select(1, active)
                    old_scores = self._scores(q_old, old_k)
                    new_scores = self._scores(q_old, k_new)
                    score_pairs += 2 * inactive.numel() * a
                    old_shift = self._shift.index_select(1, inactive)
                    shift = torch.maximum(old_shift, new_scores.amax(dim=-1, keepdim=True))
                    factor = (old_shift - shift).exp()
                    old_w = (old_scores - shift).exp()
                    new_w = (new_scores - shift).exp()
                    base_mass = self._mass.index_select(1, inactive) * factor
                    mass = base_mass - old_w.sum(dim=-1, keepdim=True) + new_w.sum(dim=-1, keepdim=True)
                    num = (self._numerator.index_select(1, inactive) * factor
                           - torch.bmm(old_w, old_v) + torch.bmm(new_w, v_new))
                    # Subtracting nearly all old mass can amplify numerical error.
                    # Guard explicitly; this scalar check can synchronize CUDA.
                    unsafe = ((mass <= base_mass * 1e-3) | (mass <= 0) | ~torch.isfinite(mass)).any()
                    unsafe = unsafe | (~torch.isfinite(num)).any()
                    if bool(unsafe.item()):
                        full = True
                    else:
                        self._queries.index_copy_(1, active, q_new)
                        self._keys.index_copy_(1, active, k_new)
                        self._values.index_copy_(1, active, v_new)
                        self._shift.index_copy_(1, inactive, shift)
                        self._mass.index_copy_(1, inactive, mass)
                        self._numerator.index_copy_(1, inactive, num)
                        sa, ma, na = self._statistics(q_new, self._keys, self._values)
                        score_pairs += a * n
                        self._shift.index_copy_(1, active, sa)
                        self._mass.index_copy_(1, active, ma)
                        self._numerator.index_copy_(1, active, na)
                        repaired = inactive.numel()
                if full:
                    self._queries, self._keys, self._values = self._project(x, work_dtype)
                    self._shift, self._mass, self._numerator = self._statistics(
                        self._queries, self._keys, self._values)
                    score_pairs += n * n
                    projected += n
                if full or a:
                    context = (self._numerator / self._mass).transpose(0, 1).reshape(n, d)
                else:
                    context = self._context

                # Independent four-state context-change tracker.
                if self._context is None:
                    self._context_target = torch.zeros(n, device=x.device, dtype=torch.bool)
                    self._context_remaining = torch.zeros(n, device=x.device, dtype=torch.float64)
                else:
                    delta = (context - self._context).abs().amax(dim=1)
                    target = torch.where(self._context_target,
                        delta > self.output_tolerance / 2., delta > self.output_tolerance)
                    changed = target != self._context_target
                    self._context_remaining = torch.where(changed, self.persistence_ms,
                        (self._context_remaining - dt_ms).clamp_min(0.))
                    self._context_target = target
                self._context = context
                if full:
                    rows = torch.arange(n, device=x.device)
                    self._published_context = context.clone()
                    self._output = self.attention.out_proj(context.to(x.dtype))
                elif a:
                    publish = mask | ((context - self._published_context).abs().amax(dim=1) > self.output_tolerance)
                    rows = publish.nonzero(as_tuple=True)[0]
                    if rows.numel():
                        chosen = context.index_select(0, rows)
                        self._published_context.index_copy_(0, rows, chosen)
                        self._output.index_copy_(0, rows, self.attention.out_proj(chosen.to(x.dtype)))
                else:
                    rows = torch.empty(0, dtype=torch.long, device=x.device)
                codes = self._context_target.to(torch.uint8) + 2 * (self._context_remaining > 0).to(torch.uint8)
                self._signature = signature
                self._steps = 0 if full else self._steps + 1
                return ContextualAttentionFrame(self._output.clone().detach(), projected, projected,
                    bool(full), score_pairs, repaired, rows.numel(), codes, self._context_remaining.clone())
        except Exception:
            self.reset()
            raise
