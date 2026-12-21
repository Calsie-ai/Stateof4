"""Small CPU-only benchmark of attention policies; no pretrained downloads.

Run from the repository root with PYTHONPATH=src. Inputs use an exact
synthetic refresh mask; this isolates attention caching, not gate quality.
"""
import argparse
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import torch

from stateof4 import (__version__, TemporalAttention, TemporalTensor,
                     AdaptiveTemporalAttention, AdaptiveAttentionPolicy)


POLICIES = ("dense", "conservative", "selective", "adaptive_safe", "adaptive_fast")
SCENARIOS = {
    "static": (0.0,),
    "sparse": (0.073,),
    "medium": (0.5,),
    "all_changed": (1.0,),
    "mixed": (0.0, 0.073, 0.073, 0.0, 0.5, 0.0, 1.0),
}


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)]


def make_stream(grid, dim, frames, fractions, seed):
    """Same features, exact dirty rows and metadata for all methods."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n = grid * grid
    x = torch.randn(n, dim, generator=rng, device="cpu")
    stream = []
    for i in range(frames):
        mask = torch.zeros(n, dtype=torch.bool, device="cpu")
        if i == 0:
            mask[:] = True
        else:
            count = round(n * fractions[(i - 1) % len(fractions)])
            rows = torch.randperm(n, generator=rng)[:count]
            mask[rows] = True
            x = x.clone()
            x[rows] += 0.5 * torch.randn(count, dim, generator=rng, device="cpu")
        # Illustrative categorical metadata, not an executed TemporalGate.
        # The actual change mask is exact by construction.
        states = mask.to(torch.uint8)
        stream.append(TemporalTensor(
            x, states, torch.zeros(n, dtype=torch.float64, device="cpu"),
            torch.zeros(n, dtype=torch.float64, device="cpu"), mask, (grid, grid)))
    return stream


def persistent_cache_bytes(layer):
    """Logical K/V/output tensor bytes, not allocator or process peak RAM."""
    if layer is None:
        return 0
    return sum(t.numel() * t.element_size()
               for t in (layer._keys, layer._values, layer._output) if t is not None)


def run_stream(model, stream, policy, refresh):
    if policy.startswith("adaptive_"):
        layer = AdaptiveTemporalAttention(model, policy=AdaptiveAttentionPolicy(
            allow_approximate=policy == "adaptive_fast"), max_reuse_steps=refresh)
    else:
        layer = None if policy == "dense" else TemporalAttention(
            model, selective_queries=policy == "selective", max_reuse_steps=refresh)
    outputs, times, q_counts, kv_counts, fulls = [], [], [], [], []
    dispatches, cache_sizes = [], []
    with torch.no_grad():
        for item in stream:
            n = item.features.shape[0]
            start = time.perf_counter_ns()
            if layer is None:
                x = item.features.unsqueeze(0)
                y, _ = model(x, x, x, need_weights=False)
                y = y.squeeze(0)
                q = kv = n
                full = True
            else:
                result = layer(item)
                y = result.features
                q, kv, full = result.query_rows, result.kv_rows, result.full_refresh
            times.append((time.perf_counter_ns() - start) / 1e6)
            dispatches.append(result.policy if policy.startswith("adaptive_") else policy)
            cache_sizes.append(persistent_cache_bytes(layer))
            outputs.append(y)
            q_counts.append(q)
            kv_counts.append(kv)
            fulls.append(full)
    return {
        "outputs": outputs, "ms": times,
        "q": q_counts, "kv": kv_counts, "full": fulls,
        "cache_bytes": cache_sizes[-1], "cache_sizes": cache_sizes, "dispatches": dispatches,
    }


def errors(outputs, reference):
    delta = torch.stack([a - b for a, b in zip(outputs, reference)])
    ref = torch.stack(reference)
    out = torch.stack(outputs)
    rmse = delta.square().mean().sqrt().item()
    cosine = torch.nn.functional.cosine_similarity(
        out.reshape(-1, out.shape[-1]), ref.reshape(-1, ref.shape[-1]), dim=1)
    return {
        "rmse": rmse,
        "max_abs_error": delta.abs().max().item(),
        "relative_l2_error": delta.norm().item() / max(ref.norm().item(), 1e-12),
        "mean_row_cosine": cosine.mean().item(),
    }


def benchmark_case(grid, scenario, dim, heads, frames, repeats, refresh):
    # Each policy gets exactly the same random weights and input sequence.
    torch.manual_seed(2026)
    model = torch.nn.MultiheadAttention(dim, heads, batch_first=True, device="cpu").eval()
    stream = make_stream(grid, dim, frames, SCENARIOS[scenario], seed=91)
    n = grid * grid
    # Warm all implementations once on this stream, without timing claims.
    for policy in POLICIES:
        run_stream(model, stream, policy, refresh)
    runs = {policy: [] for policy in POLICIES}
    for i in range(repeats):
        # Rotate policy order to reduce systematic timing bias.
        for policy in POLICIES[i % len(POLICIES):] + POLICIES[:i % len(POLICIES)]:
            runs[policy].append(run_stream(model, stream, policy, refresh))
    reference = runs["dense"][0]["outputs"]
    baseline_ms = statistics.mean([t for r in runs["dense"] for t in r["ms"]])
    metadata_bytes = sum(t.numel() * t.element_size() for t in (
        stream[0].state_codes, stream[0].remaining_ms, stream[0].cache_age_ms,
        stream[0].active_mask))
    rows = []
    for policy in POLICIES:
        result = runs[policy][0]
        timings = [t for r in runs[policy] for t in r["ms"]]
        steady = [t for r in runs[policy] for t in r["ms"][1:]]
        q, kv = sum(result["q"]), sum(result["kv"])
        err = errors(result["outputs"], reference)
        close = all(torch.allclose(a, b, rtol=1e-5, atol=1e-6)
                    for a, b in zip(result["outputs"], reference))
        active_close = all(torch.allclose(a[item.active_mask], b[item.active_mask],
                                          rtol=1e-5, atol=1e-6)
                           for a, b, item in zip(result["outputs"], reference, stream))
        record = {
            "grid": grid, "tokens": n, "scenario": scenario, "policy": policy,
            "frames": frames, "repeats": repeats,
            "input_active_fraction": sum(int(item.active_mask.sum()) for item in stream) / (n * frames),
            "mean_ms": statistics.mean(timings),
            "median_ms": statistics.median(timings),
            "p95_ms": percentile(timings, .95),
            "cold_mean_ms": statistics.mean(r["ms"][0] for r in runs[policy]),
            "post_cold_mean_ms": statistics.mean(steady),
            "speedup_vs_dense": baseline_ms / max(statistics.mean(timings), 1e-12),
            "query_rows": q, "kv_rows": kv,
            "query_key_pairs_per_head": q * n,
            "pair_reduction_fraction": 1 - q / (n * frames),
            "kv_projection_row_reduction_fraction": 1 - kv / (n * frames),
            "full_refreshes": sum(result["full"]),
            "persistent_attention_cache_bytes": result["cache_bytes"],
            "max_persistent_attention_cache_bytes": max(result["cache_sizes"]),
            "dispatch_counts": {p: result["dispatches"].count(p) for p in ("dense", "conservative", "selective")},
            "additional_input_metadata_bytes_per_frame": 0 if policy == "dense" else metadata_bytes,
            "dense_parity_all_rows": close,
            "dense_parity_active_rows": active_close,
            "frame_metrics": [
                {
                    "frame": i, "input_active_rows": int(item.active_mask.sum()),
                    "query_rows": result["q"][i], "kv_rows": result["kv"][i],
                    "full_refresh": result["full"][i],
                    "dispatch_policy": result["dispatches"][i],
                    "persistent_cache_bytes": result["cache_sizes"][i],
                    "mean_ms": statistics.mean(r["ms"][i] for r in runs[policy]),
                    "max_abs_error": (result["outputs"][i] - reference[i]).abs().max().item(),
                }
                for i, item in enumerate(stream)
            ],
            **err,
        }
        rows.append(record)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("attention_benchmark.json"))
    args = parser.parse_args()
    # Bound this runner to tiny CPU workloads; larger cases require a separate experiment.
    if (not 2 <= args.frames <= 32 or not 1 <= args.repeats <= 5
            or not 1 <= args.threads <= 4 or not 1 <= len(args.grids) <= 3
            or any(not 2 <= grid <= 16 for grid in args.grids)):
        parser.error("lightweight limits: grids 2..16 (up to 3), frames 2..32, repeats 1..5, threads 1..4")
    torch.set_num_threads(args.threads)
    dim, heads, refresh = 32, 4, 8
    report = {
        "stateof4_version": __version__, "torch_version": torch.__version__,
        "python_version": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "device": "cpu", "dtype": "float32", "threads": args.threads,
        "feature_dim": dim, "heads": heads, "refresh_steps": refresh,
        "adaptive_thresholds": {"min_selective_tokens": 256, "selective_fraction": 0.50, "dense_fraction": 0.75},
        "timing_scope": "attention call only; includes wrapper overhead and cache copies; excludes input preparation, gate, patch encoding and error calculations",
        "memory_scope": "logical persistent tensor payload, not peak allocator/process memory",
        "input_scope": "synthetic exact change mask, not measured TemporalGate or semantic task",
        "results": [],
    }
    print(f"Stateof4 {__version__} | PyTorch {torch.__version__} | CPU, {args.threads} thread(s)")
    print(" N  scenario     policy          mean ms   speedup  pairs saved   RMSE       cache B")
    for grid in args.grids:
        for scenario in SCENARIOS:
            rows = benchmark_case(grid, scenario, dim, heads, args.frames, args.repeats, refresh)
            report["results"].extend(rows)
            for r in rows:
                print(f"{r['tokens']:3d} {scenario:12s} {r['policy']:14s} "
                      f"{r['mean_ms']:9.4f} {r['speedup_vs_dense']:7.2f}x "
                      f"{r['pair_reduction_fraction'] * 100:9.2f}% "
                      f"{r['rmse']:10.3g} {r['persistent_attention_cache_bytes']:9d}")
    report["conservative_parity_pass"] = all(
        r["dense_parity_all_rows"] for r in report["results"] if r["policy"] in ("conservative", "adaptive_safe"))
    report["selective_active_parity_pass"] = all(
        r["dense_parity_active_rows"] for r in report["results"] if r["policy"] in ("selective", "adaptive_fast"))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Conservative and adaptive-safe dense parity: {report['conservative_parity_pass']}")
    print(f"Selective and adaptive-fast active-row parity: {report['selective_active_parity_pass']}")
    print(f"Saved: {args.output.resolve()}")
    if not report["conservative_parity_pass"] or not report["selective_active_parity_pass"]:
        raise SystemExit("Numerical validation failed; inspect JSON report.")


if __name__ == "__main__":
    main()
