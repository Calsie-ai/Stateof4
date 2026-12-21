"""Experimental self-attention for aligned temporal feature streams.

The base package remains importable without PyTorch. This adapter is for
inference, not training, and does not change the wrapped module's weights.
"""
from dataclasses import dataclass
from typing import Any

from .tensor_adapter import TemporalTensor


@dataclass(frozen=True)
class AttentionFrame:
    """Full attention output and actual scheduled row counts (not timings)."""
    features: Any
    query_rows: int
    kv_rows: int
    full_refresh: bool

    @property
    def total_tokens(self) -> int:
        return self.features.shape[0]

    @property
    def attention_pairs(self) -> int:
        """Query-key pairs per head, before any kernel-specific optimizations."""
        return self.query_rows * self.total_tokens

    @property
    def reused_output_rows(self) -> int:
        return self.total_tokens - self.query_rows


class TemporalAttention:
    """Cache K/V projections and optionally reuse stale attention outputs.

    Wraps an eval-mode torch.nn.MultiheadAttention with ordinary self-attention
    projections, without causal/padding masks, extra bias tokens or dropout.
    One fixed spatial sequence per instance. Inputs must be in the attention
    module's original feature space, with identical row positions over time.

    Default policy recomputes every query when any input row is refreshed,
    preserving dense attention over the supplied feature tensor if unmarked
    input rows truly did not change. selective_queries=True is approximate:
    active queries attend to ALL keys/values, but inactive output rows are
    reused and can be stale even when their own input is unchanged.

    Reset on stream, position, model-weight, device, or dtype changes. Every
    max_reuse_steps calls after a cold start, refresh all projections/output.
    This refreshes attention only, not any upstream encoder cache.
    """

    def __init__(self, attention, *, selective_queries: bool = False,
                 max_reuse_steps: int = 8):
        try:
            import torch
        except ImportError as exc:
            raise ImportError('TemporalAttention requires PyTorch: pip install "stateof4[torch]"') from exc
        if not isinstance(attention, torch.nn.MultiheadAttention):
            raise TypeError("attention must be torch.nn.MultiheadAttention")
        if (attention.in_proj_weight is None or attention.kdim != attention.embed_dim
                or attention.vdim != attention.embed_dim or attention.bias_k is not None
                or attention.bias_v is not None or attention.add_zero_attn):
            raise ValueError("only standard same-dimension self-attention is supported")
        if attention.training or attention.out_proj.training:
            raise ValueError("call attention.eval() first")
        if type(selective_queries) is not bool:
            raise TypeError("selective_queries must be bool")
        if type(max_reuse_steps) is not int or max_reuse_steps < 1:
            raise ValueError("max_reuse_steps must be a positive integer")
        self._torch = torch
        self.attention = attention
        self.selective_queries = selective_queries
        self.max_reuse_steps = max_reuse_steps
        self.reset()

    def reset(self):
        """Discard all cached attention state."""
        self._keys = self._values = self._output = None
        self._signature = None
        self._steps = 0

    def __call__(self, temporal: TemporalTensor, *, force_refresh: bool = False) -> AttentionFrame:
        return self.forward(temporal, force_refresh=force_refresh)

    def _validate_input(self, temporal):
        torch = self._torch
        module = self.attention
        if module.training or module.out_proj.training:
            raise ValueError("attention must remain in eval mode")
        if not isinstance(temporal, TemporalTensor):
            raise TypeError("expected a TemporalTensor")
        x, mask = temporal.features, temporal.active_mask
        d = module.embed_dim
        if (not isinstance(x, torch.Tensor) or x.ndim != 2
                or x.shape[1] != d or not x.shape[0] or not x.is_floating_point()):
            raise ValueError("features must be a nonempty floating tensor [N, embed_dim]")
        n = x.shape[0]
        gh, gw = temporal.grid_shape
        if gh <= 0 or gw <= 0 or gh * gw != n:
            raise ValueError("grid shape must match feature rows")
        if (not isinstance(mask, torch.Tensor) or mask.shape != (n,)
                or mask.dtype != torch.bool or mask.device != x.device):
            raise ValueError("active_mask must be a bool tensor [N] on the feature device")
        for param in module.parameters():
            if param.device != x.device or param.dtype != x.dtype:
                raise ValueError("attention parameters must match feature device and dtype")
        signature = (tuple(x.shape), temporal.grid_shape, x.device, x.dtype)
        if self._signature is not None and self._signature != signature:
            raise ValueError("stream shape/device/dtype changed; reset before a new stream")
        return x, mask, signature

    def _project_rows(self, x, active, q_rows):
        """Project the scheduled rows; subclasses may change execution only."""
        F = self._torch.nn.functional
        module = self.attention
        d = module.embed_dim
        wq, wk, wv = module.in_proj_weight.split(d, dim=0)
        bq, bk, bv = (module.in_proj_bias.split(d) if module.in_proj_bias is not None
                      else (None, None, None))
        k = v = q = None
        if active.numel():
            selected = x.index_select(0, active)
            k = F.linear(selected, wk, bk)
            v = F.linear(selected, wv, bv)
        if q_rows.numel():
            q = F.linear(x.index_select(0, q_rows), wq, bq)
        return q, k, v

    def forward(self, temporal: TemporalTensor, *, force_refresh: bool = False) -> AttentionFrame:
        torch = self._torch
        F = torch.nn.functional
        module = self.attention
        try:
            x, mask, signature = self._validate_input(temporal)
            n, d = x.shape

            # Disable autocast so cached projections always use the input dtype.
            with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                full = self._output is None or force_refresh or self._steps + 1 >= self.max_reuse_steps
                all_rows = torch.arange(n, device=x.device)
                active = all_rows if full else mask.nonzero(as_tuple=True)[0]
                a = active.numel()
                q_rows = active if self.selective_queries or not a else all_rows
                qn = q_rows.numel()
                q, k, v = self._project_rows(x, active, q_rows)
                if a:
                    if full:
                        self._keys, self._values = k.contiguous(), v.contiguous()
                    else:
                        self._keys.index_copy_(0, active, k)
                        self._values.index_copy_(0, active, v)
                if qn:
                    h = module.num_heads
                    hd = d // h

                    def heads(z):
                        return z.reshape(-1, h, hd).transpose(0, 1).unsqueeze(0)

                    attended = F.scaled_dot_product_attention(
                        heads(q), heads(self._keys), heads(self._values),
                        dropout_p=0.0, is_causal=False)
                    attended = attended.squeeze(0).transpose(0, 1).reshape(qn, d)
                    y = module.out_proj(attended)
                    if full:
                        self._output = y
                    else:
                        self._output.index_copy_(0, q_rows, y)
                self._steps = 0 if full else self._steps + 1
                self._signature = signature
                return AttentionFrame(self._output.clone().detach(), qn, a, bool(full))
        except Exception:
            # Never retain a partially updated cache following a failure.
            self.reset()
            raise

class PackedTemporalAttention(TemporalAttention):
    """Same scheduling/cache policy with packed QKV or KV projections.

    Reduces separate linear calls; does not promise a fused CUDA kernel.
    Numerical results can differ slightly due to floating-point execution.
    """

    def _project_rows(self, x, active, q_rows):
        F = self._torch.nn.functional
        module = self.attention
        d = module.embed_dim
        weight, bias = module.in_proj_weight, module.in_proj_bias
        if not active.numel():
            return None, None, None
        selected = x.index_select(0, active)
        # Scheduler guarantees equal row order when the row counts match.
        if active.numel() == q_rows.numel():
            return F.linear(selected, weight, bias).split(d, dim=-1)
        k, v = F.linear(selected, weight[d:], None if bias is None else bias[d:]).split(d, dim=-1)
        q = F.linear(x.index_select(0, q_rows), weight[:d], None if bias is None else bias[:d])
        return q, k, v
