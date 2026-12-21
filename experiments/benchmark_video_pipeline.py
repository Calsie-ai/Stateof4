"""Opt-in real-video CPU/CUDA benchmark, using local random-weight layers.

No pretrained weights, network calls, training, or paid APIs. Real pixels,
but not a semantic video model. Resize/decode and error checks excluded from
pipeline timing. Run from repo root with PYTHONPATH=src.
"""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from stateof4 import (
    __version__, TemporalGate, GateResult, TorchPatchEncoder, TensorAdapter,
    TemporalTensor, TemporalAttention, AdaptiveTemporalAttention, AdaptiveAttentionPolicy,
    TorchTemporalGate, TorchNativePatchEncoder, TimedAdaptiveTemporalAttention, ContextualTemporalAttention,
    PackedTemporalAttention, CompiledTorchTemporalGate,
)

from stateof4.torch_native import TorchBinaryReferenceGate

BASE_MODES = ("dense", "binary_threshold", "coupled", "decoupled",
              "binary_exact", "decoupled_exact", "adaptive_exact")
MODES = BASE_MODES + ("native_coupled", "native_decoupled", "native_exact", "native_adaptive_exact",
                      "native_binary_threshold", "native_binary_exact",
                      "native_adaptive_decoupled", "native_hysteresis_decoupled", "native_timed_decoupled",
                      "native_hysteresis_exact", "native_timed_exact", "native_selective_exact",
                      "native_selective_decoupled", "native_context_exact", "native_context_decoupled", "native_context_gate",
                      "native_binary_packed_threshold", "native_binary_packed_selective",
                      "native_packed_decoupled", "native_packed_selective_decoupled",
                      "native_compiled_packed_decoupled", "native_compiled_packed_selective_decoupled")


class BinaryReferenceGate(TemporalGate):
    """Matched binary cache invalidation with no temporal state tracking."""
    def __init__(self, resolution, patch_size, *, exact=False):
        super().__init__(resolution, patch_size)
        self.exact = exact

    def update(self, frame, dt_ms, *, force_refresh=False):
        shape = self.grid_shape
        if self._reference is None:
            self._reference = frame.copy()
            self._age = np.zeros(shape, dtype=np.float64)
            self._zeros = np.zeros(shape, dtype=np.float64)
            self._states = np.full(shape, "0")
            active = np.ones(shape, bool)
        else:
            self._age += dt_ms
            if self.exact:
                d = (frame != self._reference).any(axis=2)
                h, w = shape
                p = self.patch_size
                drift = d.reshape(h, p, w, p).any(axis=(1, 3))
            else:
                drift = self._density(frame, self._reference, self.activation_threshold) >= self.min_activity_fraction
            active = drift | (self._age >= self.max_reuse_ms)
            if force_refresh:
                active[:] = True
            pixels = np.repeat(np.repeat(active, self.patch_size, axis=0), self.patch_size, axis=1)
            self._reference[pixels] = frame[pixels]
            self._age[active] = 0
        return GateResult(active, self._states, self._zeros, self._age.copy())


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def choose_video():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(title="Select local benchmark video",
            filetypes=[("Video", "*.mp4 *.avi *.mkv *.mov *.webm"), ("All files", "*.*")])
    finally:
        root.destroy()


class Pipeline:
    def __init__(self, mode, projection, mha, size, patch, device, dwell_ms=100., context_tolerance=.001):
        self.mode, self.projection, self.mha, self.device = mode, projection, mha, device
        self.n = (size // patch) ** 2
        self.encoder = self.attention = None
        self.native = mode.startswith("native_")
        self.binary = mode.startswith("binary_")
        if self.native:
            policy = {"native_coupled": "coupled", "native_decoupled": "decoupled",
                      "native_exact": "decoupled_exact", "native_adaptive_exact": "decoupled_exact",
                      "native_binary_threshold": "decoupled", "native_binary_exact": "decoupled_exact",
                      "native_adaptive_decoupled": "decoupled", "native_hysteresis_decoupled": "decoupled",
                      "native_timed_decoupled": "decoupled", "native_hysteresis_exact": "decoupled_exact",
                      "native_timed_exact": "decoupled_exact", "native_selective_exact": "decoupled_exact",
                      "native_selective_decoupled": "decoupled", "native_context_exact": "decoupled_exact",
                      "native_context_decoupled": "decoupled", "native_context_gate": "decoupled",
                      "native_binary_packed_threshold": "decoupled", "native_binary_packed_selective": "decoupled",
                      "native_packed_decoupled": "decoupled", "native_packed_selective_decoupled": "decoupled",
                      "native_compiled_packed_decoupled": "decoupled",
                      "native_compiled_packed_selective_decoupled": "decoupled"}[mode]
            gate_type = (TorchBinaryReferenceGate if mode.startswith("native_binary_") else
                         CompiledTorchTemporalGate if mode.startswith("native_compiled_") else TorchTemporalGate)
            gate = gate_type(size, patch, refresh_policy=policy, device=device)
            self.encoder = TorchNativePatchEncoder.from_conv2d(projection, gate)
            if "_packed_" in mode:
                self.attention = PackedTemporalAttention(mha, selective_queries="selective" in mode)
            elif mode.startswith("native_context_"):
                self.attention = ContextualTemporalAttention(mha,
                    output_tolerance=context_tolerance if mode == "native_context_gate" else 0.)
            elif mode.startswith("native_selective_"):
                self.attention = TemporalAttention(mha, selective_queries=True)
            elif mode.startswith(("native_timed_", "native_hysteresis_")):
                dwell = 0. if mode.startswith("native_hysteresis_") else dwell_ms
                self.attention = TimedAdaptiveTemporalAttention(mha, policy=AdaptiveAttentionPolicy(
                    allow_approximate=True), enter_ms=dwell, exit_ms=dwell)
            elif mode.startswith("native_adaptive_"):
                self.attention = AdaptiveTemporalAttention(mha, policy=AdaptiveAttentionPolicy(
                    allow_approximate=True))
            else:
                self.attention = TemporalAttention(mha)
        elif mode != "dense":
            policy = "decoupled_exact" if mode == "adaptive_exact" else mode
            self.binary = mode.startswith("binary_")
            gate = (BinaryReferenceGate(size, patch, exact=mode == "binary_exact")
                    if self.binary else TemporalGate(size, patch, refresh_policy=policy))
            self.encoder = TorchPatchEncoder.from_conv2d(projection, gate)
            if self.binary:
                self.zeros = torch.zeros(self.n, device=device, dtype=torch.float64)
                self.codes = torch.zeros(self.n, device=device, dtype=torch.uint8)
            self.attention = (AdaptiveTemporalAttention(mha, policy=AdaptiveAttentionPolicy(
                allow_approximate=True)) if mode == "adaptive_exact" else TemporalAttention(mha))

    def run(self, frame, dt):
        if self.mode == "dense":
            x = torch.from_numpy(frame).to(self.device, dtype=torch.float32)
            x = x.permute(2, 0, 1).unsqueeze(0) / 255.
            f = self.projection(x).flatten(2).transpose(1, 2).squeeze(0)
            y = self.mha(f[None], f[None], f[None], need_weights=False)[0][0]
            self.last_pairs, self.last_output_rows, self.last_repaired = self.n ** 2, self.n, 0
            return f, y, self.n, self.n, self.n, "dense", None
        if self.native:
            # One raw-frame transfer. The gate, metadata and feature cache
            # remain device-resident; no TensorAdapter NumPy conversion.
            tensor = self.encoder.encode(torch.from_numpy(frame).to(self.device), dt)
            out = (self.attention(tensor, dt) if isinstance(self.attention, (TimedAdaptiveTemporalAttention, ContextualTemporalAttention))
                   else self.attention(tensor))
            self.last_pairs = out.attention_pairs
            self.last_output_rows = self.n - out.reused_output_rows
            self.last_repaired = getattr(out, "repaired_rows", 0)
            return (tensor.features, out.features, self.encoder.last_computed_tokens,
                    out.query_rows, out.kv_rows, getattr(out, "policy", "conservative"),
                    tensor.active_mask.reshape(tensor.grid_shape))
        encoded = self.encoder.encode(frame, dt)
        if self.binary:
            # Matched binary baseline has no four-state metadata conversion.
            mask = torch.from_numpy(encoded.gate.active_mask.ravel().copy()).to(self.device)
            tensor = TemporalTensor(encoded.features, self.codes, self.zeros,
                                    self.zeros, mask, encoded.gate.active_mask.shape)
        else:
            tensor = TensorAdapter.prepare(encoded)
        out = self.attention(tensor)
        self.last_pairs = out.attention_pairs
        self.last_output_rows = self.n - out.reused_output_rows
        self.last_repaired = 0
        return (encoded.features, out.features, encoded.computed_tokens,
                out.query_rows, out.kv_rows, getattr(out, "policy", "conservative"),
                encoded.gate.active_mask)

    def cache_bytes(self):
        if self.encoder is None:
            return 0
        gate = self.encoder.gate
        arrays = [getattr(gate, k, None) for k in
                  ("_previous", "_reference", "_target", "_remaining", "_age", "_zeros", "_states",
                   "_binary_codes", "_binary_remaining")]
        tensors = [self.encoder._cache, self.attention._keys,
                   self.attention._values, self.attention._output]
        tensors.extend(getattr(self.attention, name, None) for name in
            ("_queries", "_shift", "_mass", "_numerator", "_context", "_published_context",
             "_context_target", "_context_remaining"))
        if self.native:
            tensors.extend(a for a in arrays if isinstance(a, torch.Tensor))
            # Initial previous and reference may alias; count unique storage.
            tensors = list({t.data_ptr(): t for t in tensors if t is not None}.values())
        if self.binary:
            tensors.extend([self.zeros, self.codes])
        return (sum(a.nbytes for a in arrays if isinstance(a, np.ndarray))
                + sum(t.numel() * t.element_size() for t in tensors if t is not None))


def p95(values):
    return sorted(values)[max(0, math.ceil(.95 * len(values)) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="If omitted, open local file picker.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--patch", type=int, default=14)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dwell-ms", type=float, default=100., help="High/low mode persistence for timed policies")
    parser.add_argument("--context-tolerance", type=float, default=.001, help="Pre-projection context difference threshold for native_context_gate")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(BASE_MODES))
    parser.add_argument("--output", type=Path, default=Path("video_pipeline_benchmark.json"))
    args = parser.parse_args()
    if (min(args.frames, args.stride, args.size, args.patch, args.dim, args.heads, args.threads) < 1
            or args.size % args.patch or args.dim % args.heads):
        parser.error("positive dimensions/counts required; size divisible by patch and dim by heads")
    if not math.isfinite(args.context_tolerance) or args.context_tolerance < 0:
        parser.error("context-tolerance must be finite and nonnegative")
    if not math.isfinite(args.dwell_ms) or args.dwell_ms < 0:
        parser.error("dwell-ms must be finite and nonnegative")
    if args.modes.count("dense") != 1 or len(set(args.modes)) != len(args.modes):
        parser.error("include dense once and no duplicate modes")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this PyTorch installation; choose --device cpu")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    video = args.video or choose_video()
    if not video:
        raise SystemExit("No video selected.")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise SystemExit("Video frame rate unavailable; cannot assign nominal time intervals.")
    n = (args.size // args.patch) ** 2
    print(f"Stateof4 {__version__} | {device} | {n} patches | up to {args.frames} frames")
    print("Random-weight local patch projection + one attention layer; no downloads.")
    projection = torch.nn.Conv2d(3, args.dim, args.patch, stride=args.patch).to(device).eval()
    mha = torch.nn.MultiheadAttention(args.dim, args.heads, batch_first=True).to(device).eval()
    stats = {m: {"frames": [], "feature_sq": 0., "output_sq": 0.,
                 "feature_max": 0., "output_max": 0., "elements": 0,
                 "max_cache_bytes": 0} for m in args.modes}
    pipelines = None
    processed = 0
    source_i = -1
    t_decode = 0.
    try:
        with torch.no_grad():
            while processed < args.frames:
                decode_start = time.perf_counter_ns()
                ok, bgr = cap.read()
                if not ok:
                    break
                source_i += 1
                if source_i % args.stride:
                    continue
                frame = cv2.cvtColor(cv2.resize(bgr, (args.size, args.size),
                                              interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                t_decode += (time.perf_counter_ns() - decode_start) / 1e6
                if pipelines is None:
                    # Warm every path on this frame, then discard every cache.
                    for mode in args.modes:
                        warm = Pipeline(mode, projection, mha, args.size, args.patch, device,
                                        args.dwell_ms, args.context_tolerance)
                        warm.run(frame, 0.)
                        if mode.startswith("native_compiled_"):
                            print(f"Compiling gate for {mode} (excluded from timing)...", flush=True)
                            warm.run(frame, 1000. * args.stride / fps)
                            # Warm the steady-state non-aliasing reference as well.
                            warm.run(frame, 1000. * args.stride / fps)
                            sync(device)
                        del warm
                    sync(device)
                    pipelines = {m: Pipeline(m, projection, mha, args.size, args.patch, device, args.dwell_ms, args.context_tolerance)
                                 for m in args.modes}
                dt = 0. if processed == 0 else 1000. * args.stride / fps
                order = args.modes[processed % len(args.modes):] + args.modes[:processed % len(args.modes)]
                outputs = {}
                for mode in order:
                    sync(device)
                    start = time.perf_counter_ns()
                    outputs[mode] = pipelines[mode].run(frame, dt)
                    sync(device)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    stats[mode]["frames"].append({"index": processed, "source_frame": source_i,
                                                  "nominal_timestamp_ms": source_i * 1000. / fps,
                                                  "pipeline_ms": elapsed})
                dense_f, dense_y, *_ = outputs["dense"]
                for mode, (features, output, patch_rows, q, kv, dispatch, _) in outputs.items():
                    s = stats[mode]
                    df = features - dense_f
                    dy = output - dense_y
                    s["feature_sq"] += df.square().sum().item()
                    s["output_sq"] += dy.square().sum().item()
                    s["feature_max"] = max(s["feature_max"], df.abs().max().item())
                    s["output_max"] = max(s["output_max"], dy.abs().max().item())
                    s["elements"] += dense_y.numel()
                    s["max_cache_bytes"] = max(s["max_cache_bytes"], pipelines[mode].cache_bytes())
                    s["frames"][-1].update(patch_rows=int(patch_rows), query_rows=int(q), kv_rows=int(kv),
                        dispatch=dispatch, score_pairs=pipelines[mode].last_pairs,
                        output_rows=pipelines[mode].last_output_rows, repaired_rows=pipelines[mode].last_repaired,
                        feature_rmse=df.square().mean().sqrt().item(),
                        attention_rmse=dy.square().mean().sqrt().item())
                    controller = getattr(pipelines[mode].attention, "controller", None)
                    if controller is not None:
                        s["frames"][-1].update(control_state=controller.state.state.value,
                                               control_remaining_ms=controller.state.remaining_ms,
                                               committed_dense=controller.committed_dense)
                for binary, decoupled in (("binary_threshold", "decoupled"),
                                           ("binary_exact", "decoupled_exact"),
                                           ("coupled", "native_coupled"),
                                           ("decoupled", "native_decoupled"),
                                           ("decoupled_exact", "native_exact"),
                                           ("decoupled_exact", "native_adaptive_exact"),
                                           ("native_binary_threshold", "native_decoupled"),
                                           ("native_binary_exact", "native_exact"),
                                           ("native_decoupled", "native_adaptive_decoupled"),
                                           ("native_decoupled", "native_hysteresis_decoupled"),
                                           ("native_decoupled", "native_timed_decoupled"),
                                           ("native_exact", "native_hysteresis_exact"),
                                           ("native_exact", "native_timed_exact"),
                                           ("native_exact", "native_selective_exact"),
                                           ("native_exact", "native_context_exact"),
                                           ("native_decoupled", "native_selective_decoupled"),
                                           ("native_decoupled", "native_context_decoupled"),
                                           ("native_decoupled", "native_context_gate")):
                    if binary in outputs and decoupled in outputs:
                        a, b = outputs[binary][-1], outputs[decoupled][-1]
                        if isinstance(a, torch.Tensor):
                            a = a.cpu().numpy()
                        if isinstance(b, torch.Tensor):
                            b = b.cpu().numpy()
                        np.testing.assert_array_equal(a, b)
                        if binary.startswith("native_binary_"):
                            # Identical validity decisions should produce identical
                            # patch and conservative attention outputs, within tolerance.
                            torch.testing.assert_close(outputs[binary][0], outputs[decoupled][0],
                                                       rtol=1e-5, atol=1e-6)
                            torch.testing.assert_close(outputs[binary][1], outputs[decoupled][1],
                                                       rtol=1e-5, atol=1e-6)
                # Compare packed/compiled paths to matched policies, not just dense.
                for reference_mode, optimized_mode in (
                    ("native_binary_threshold", "native_binary_packed_threshold"),
                    ("native_decoupled", "native_packed_decoupled"),
                    ("native_selective_decoupled", "native_packed_selective_decoupled"),
                    ("native_binary_packed_threshold", "native_packed_decoupled"),
                    ("native_binary_packed_selective", "native_packed_selective_decoupled"),
                    ("native_packed_decoupled", "native_compiled_packed_decoupled"),
                    ("native_packed_selective_decoupled", "native_compiled_packed_selective_decoupled"),
                ):
                    if reference_mode in outputs and optimized_mode in outputs:
                        a, b = outputs[reference_mode], outputs[optimized_mode]
                        torch.testing.assert_close(a[-1], b[-1], rtol=0, atol=0)
                        assert a[2:5] == b[2:5], (reference_mode, optimized_mode, "row counts")
                        torch.testing.assert_close(a[0], b[0], rtol=1e-5, atol=1e-6)
                        torch.testing.assert_close(a[1], b[1], rtol=1e-4, atol=2e-6)
                        if optimized_mode.startswith("native_compiled_"):
                            gate_a, gate_b = pipelines[reference_mode].encoder.gate, pipelines[optimized_mode].encoder.gate
                            for attr in ("_target", "_remaining", "_age", "_reference"):
                                torch.testing.assert_close(getattr(gate_a, attr), getattr(gate_b, attr), rtol=0, atol=0)
                for context_mode, reference_mode in (
                    ("native_context_exact", "native_exact"),
                    ("native_context_decoupled", "native_decoupled"),
                    ("native_context_gate", "native_decoupled"),
                ):
                    if context_mode in outputs and reference_mode in outputs:
                        delta = outputs[context_mode][1] - outputs[reference_mode][1]
                        info = stats[context_mode]
                        info["matched_context_sq"] = info.get("matched_context_sq", 0.) + delta.square().sum().item()
                        info["frames"][-1]["matched_context_rmse"] = delta.square().mean().sqrt().item()
                processed += 1
                if processed % 10 == 0 or processed == args.frames:
                    print(f"Processed {processed}/{args.frames} frames across {len(args.modes)} modes", flush=True)
    finally:
        cap.release()
    if not processed:
        raise SystemExit("No frames decoded.")
    baseline = statistics.mean(f["pipeline_ms"] for f in stats["dense"]["frames"])
    print("\nMode                 mean ms    speedup    patch reuse   pair saving   output RMSE  proj saved   switches  dense switches")
    total = n * processed
    for mode, s in stats.items():
        records = s["frames"]
        timings = [f["pipeline_ms"] for f in records]
        s["policy_switches"] = sum(a["dispatch"] != b["dispatch"] for a,b in zip(records, records[1:]))
        s["dense_boundary_switches"] = sum((a["dispatch"] == "dense") != (b["dispatch"] == "dense")
                                           for a,b in zip(records, records[1:]))
        s["mean_ms"] = statistics.mean(timings)
        s["median_ms"] = statistics.median(timings)
        s["p95_ms"] = p95(timings)
        s["speedup_vs_dense"] = baseline / max(s["mean_ms"], 1e-12)
        s["patch_reuse_fraction"] = 1 - sum(f["patch_rows"] for f in records) / total
        s["attention_pair_reduction_fraction"] = 1 - sum(f["score_pairs"] for f in records) / (total * n)
        s["output_row_reduction_fraction"] = 1 - sum(f["output_rows"] for f in records) / total
        s["context_repaired_rows"] = sum(f["repaired_rows"] for f in records)
        s["kv_row_reduction_fraction"] = 1 - sum(f["kv_rows"] for f in records) / total
        s["feature_rmse"] = math.sqrt(s.pop("feature_sq") / s["elements"])
        s["output_rmse"] = math.sqrt(s.pop("output_sq") / s["elements"])
        if "matched_context_sq" in s:
            s["matched_conservative_rmse"] = math.sqrt(s.pop("matched_context_sq") / s["elements"])
        print(f'{mode:20s} {s["mean_ms"]:9.3f} {s["speedup_vs_dense"]:8.2f}x '
              f'{s["patch_reuse_fraction"]:10.2%} {s["attention_pair_reduction_fraction"]:12.2%} {s["output_rmse"]:12.6g} {s["output_row_reduction_fraction"]:10.2%} {s["policy_switches"]:8d} {s["dense_boundary_switches"]:14d}')
    for mode, s in stats.items():
        if "matched_conservative_rmse" in s:
            print(f"{mode}: RMSE vs matched conservative attention = {s['matched_conservative_rmse']:.8g}")
    report = {
        "stateof4_version": __version__, "torch_version": torch.__version__,
        "device": str(device), "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "platform": platform.platform(), "threads": args.threads, "video": Path(video).name,
        "nominal_fps": fps, "stride": args.stride, "processed_frames": processed,
        "size": args.size, "patch": args.patch, "tokens": n, "feature_dim": args.dim, "heads": args.heads,
        "controller_dwell_ms": args.dwell_ms, "context_tolerance": args.context_tolerance,
        "mean_selected_decode_resize_ms": t_decode / processed,
        "scope": "real video, untrained fixed random-weight patch projection plus one self-attention layer",
        "timing_scope": "patch-to-attention pipeline, including gate, transfers, metadata, copies; excludes decode/resize, warmup and error checks",
        "memory_scope": "max logical persistent cache payload per pipeline, not peak allocator or process RAM",
        "timestamp_scope": "nominal constant frame rate, not per-frame presentation timestamps",
        "results": stats,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
