"""Compare original ICCV 2023 EventfulBlock to Stateof4 token policies.

Requires a separate checkout of wision-lab/eventful-transformer.
No pretrained weights, downloads, training or external inference.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stateof4 import FourStateTokenPolicy, SharedFourStateTokenPolicy, __version__

MODES = ("dense", "binary_low", "binary", "binary_high", "four_equal", "four_adaptive",
         "shared_equal", "shared_adaptive")
GATE_NAMES = ("qkv_gate", "projection_gate", "mlp_gate")
UPSTREAM_SHA = "141981daeb332025f58e54bc527c694725ea1479"


def create_pipeline(mode, dense_blocks, options, threshold):
    from eventful_transformer.base import ExtendedModule
    from eventful_transformer.blocks import Block, EventfulBlock
    from eventful_transformer.policies import TokenNormThreshold

    class PolicyAdapter(ExtendedModule):
        def __init__(self, multipliers):
            super().__init__()
            self.controller = FourStateTokenPolicy(threshold, multipliers=multipliers)
            self.dt = 0.

        def observe(self, module, args):
            self.controller.observe(args[0], self.dt)

        def forward(self, error, dim=-1):
            if dim != -1:
                raise ValueError("only rowwise feature gates are supported")
            return self.controller.select(error)

        def reset_self(self):
            self.controller.reset()

    class SharedAdapter(ExtendedModule):
        def __init__(self, controller):
            super().__init__()
            self.controller = controller
            self.dt = 0.

        def observe(self, module, args):
            self.controller.observe(args[0], self.dt)

        def forward(self, error, dim=-1):
            if dim != -1:
                raise ValueError("only rowwise feature gates are supported")
            return self.controller.select(error)

    shared = (SharedFourStateTokenPolicy(threshold,
                multipliers=(1.,)*4 if mode == "shared_equal" else (1.5, 1., 1.25, .75))
              if mode.startswith("shared_") else None)
    blocks, policies = [], []
    shared_observer = None
    for dense in dense_blocks:
        block = (Block(**options) if mode == "dense" else EventfulBlock(**options))
        block.load_state_dict(dense.state_dict(), strict=True)
        if mode != "dense":
            for name in GATE_NAMES:
                gate = getattr(block, name)
                if shared is not None:
                    policy = SharedAdapter(shared)
                    gate.policy = policy
                    # Observe first block's normalized QKV input once per frame.
                    # Every other gate reads the same states but uses local error.
                    if shared_observer is None:
                        assert name == "qkv_gate"
                        gate.register_forward_pre_hook(policy.observe)
                        shared_observer = policy
                    policies.append(policy)
                elif mode.startswith("four_"):
                    multipliers = (1.,)*4 if mode == "four_equal" else (1.5, 1., 1.25, .75)
                    policy = PolicyAdapter(multipliers)
                    gate.policy = policy
                    gate.register_forward_pre_hook(policy.observe)
                    policies.append(policy)
                else:
                    factor = {"binary_low": .75, "binary": 1., "binary_high": 1.5}[mode]
                    gate.policy = TokenNormThreshold(threshold=threshold * factor)
        blocks.append(block)
    device = next(dense_blocks[0].parameters()).device
    model = torch.nn.Sequential(*blocks).to(device).eval()

    # Count actual scheduled rows equally for dense and eventful paths.
    counts = [0, 0, 0]
    for block in blocks:
        for i, name in enumerate(("qkv", "projection", "mlp_1")):
            def count(module, args, i=i):
                counts[i] += args[0].shape[-2]
            getattr(block, name).register_forward_pre_hook(count)

    def run(x, dt):
        counts[:] = [0, 0, 0]
        if shared_observer is not None:
            shared_observer.dt = dt
        else:
            for p in policies:
                p.dt = dt
        # Upstream gates hold and mutate input reference tensors.
        out = model(x.clone())
        return out.clone(), tuple(counts)

    def reset():
        for block in blocks:
            block.reset()
        if shared is not None:
            shared.reset()

    return run, reset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--video", type=Path)
    p.add_argument("--synthetic", action="store_true", help="Tiny smoke test, no video")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--patch", type=int, default=14)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--threshold", type=float, default=.1)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--output", type=Path, default=Path("eventful_benchmark.json"))
    args = p.parse_args()
    if (min(args.frames, args.size, args.patch, args.dim, args.heads, args.layers) < 1
            or args.size % args.patch or args.dim % args.heads or not math.isfinite(args.threshold)
            or args.threshold < 0 or args.modes.count("dense") != 1
            or len(set(args.modes)) != len(args.modes)):
        p.error("invalid dimensions, threshold or modes; include dense exactly once")
    if not (args.upstream / "eventful_transformer" / "blocks.py").is_file():
        p.error("--upstream must point to the original repository checkout")
    sys.path.insert(0, str(args.upstream.resolve()))
    from eventful_transformer.blocks import Block
    from eventful_transformer.counting import CountedLinear
    import subprocess
    rev = subprocess.run(["git", "-C", str(args.upstream), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    if rev != UPSTREAM_SHA:
        p.error(f"checkout expected upstream commit {UPSTREAM_SHA}; found {rev or 'unknown'}")

    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    device = torch.device(args.device)
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    grid = args.size // args.patch
    options = dict(dim=args.dim, heads=args.heads, input_size=(grid, grid), mlp_ratio=4)
    embedding = torch.nn.Conv2d(3, args.dim, args.patch, stride=args.patch).to(device).eval()
    # Identical fixed spatial embedding in all modes.
    positions = torch.randn(1, grid**2, args.dim, device=device) * .02
    dense_blocks = [Block(**options).to(device).eval() for _ in range(args.layers)]
    # Upstream CountedLinear allocates zero weights for checkpoint loading.
    # Initialize exactly once before copying to every comparison pipeline.
    with torch.no_grad():
        for block in dense_blocks:
            for layer in block.modules():
                if isinstance(layer, CountedLinear):
                    torch.nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                    bound = 1. / math.sqrt(layer.in_features)
                    torch.nn.init.uniform_(layer.bias, -bound, bound)
                    if not torch.count_nonzero(layer.weight).item():
                        raise RuntimeError("invalid zero-initialized Transformer projection")
    pipes = {m: create_pipeline(m, dense_blocks, options, args.threshold) for m in args.modes}

    cap = None
    if args.synthetic:
        fps = 30.
    else:
        import cv2
        from benchmark_video_pipeline import choose_video
        path = args.video or choose_video()
        if not path:
            p.error("no video selected")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            p.error("cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            cap.release()
            p.error("video FPS unavailable")

    print(f"Stateof4 {__version__} | original EventfulBlock {rev[:8]} | {device} | {grid**2} tokens | {args.layers} blocks")
    print("Identical random weights; transformer-only timing, excludes decode and common embedding.")
    stats = {m: dict(times=[], rows=[0, 0, 0], sq=0., elements=0, max_error=0.) for m in pipes}
    processed = 0
    try:
        with torch.no_grad():
            for i in range(args.frames):
                if cap is None:
                    frame = np.zeros((args.size, args.size, 3), dtype=np.uint8)
                    if i % 4:
                        frame[:args.patch, :args.patch] = 100
                else:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frame = cv2.cvtColor(cv2.resize(bgr, (args.size, args.size)), cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(frame).to(device).permute(2, 0, 1)[None].float() / 255.
                x = embedding(x).flatten(2).transpose(1, 2) + positions
                if i == 0:
                    for run, reset in pipes.values():
                        run(x, 0.)
                        run(x, 1000./fps)
                        reset()
                    sync()
                outputs = {}
                order = args.modes[i % len(args.modes):] + args.modes[:i % len(args.modes)]
                for mode in order:
                    run = pipes[mode][0]
                    sync()
                    t = time.perf_counter_ns()
                    y, rows = run(x, 0. if i == 0 else 1000./fps)
                    sync()
                    s = stats[mode]
                    s["times"].append((time.perf_counter_ns()-t)/1e6)
                    s["rows"] = [a+b for a,b in zip(s["rows"], rows)]
                    outputs[mode] = (y, rows)
                dense_y = outputs["dense"][0]
                if i == 0:
                    # Reject a degenerate identity stack (e.g., zero weights).
                    dense_change = (dense_y - x).abs().max().item()
                    print(f"Dense non-identity check: max |output-input| = {dense_change:.6g}")
                    if not math.isfinite(dense_change) or dense_change <= 1e-6:
                        raise RuntimeError("degenerate Transformer stack; benchmark invalid")
                for mode, (y, rows) in outputs.items():
                    if not torch.isfinite(y).all():
                        raise RuntimeError(f"nonfinite output in {mode} frame {i}")
                    if i == 0:
                        torch.testing.assert_close(y, dense_y, rtol=1e-4, atol=1e-5)
                    d = y - dense_y
                    s = stats[mode]
                    s["sq"] += d.square().sum().item()
                    s["elements"] += d.numel()
                    s["max_error"] = max(s["max_error"], d.abs().max().item())
                for control in ("four_equal", "shared_equal"):
                    if control in outputs and "binary" in outputs:
                        assert outputs[control][1] == outputs["binary"][1], f"{control} row counts differ"
                        torch.testing.assert_close(outputs[control][0], outputs["binary"][0], rtol=1e-5, atol=1e-6)
                processed += 1
                if processed % 10 == 0 or processed == args.frames:
                    print(f"Processed {processed}/{args.frames} frames", flush=True)
    finally:
        if cap is not None:
            cap.release()
    if not processed:
        raise SystemExit("No frames processed")
    baseline = statistics.mean(stats["dense"]["times"])
    total = processed * grid**2 * args.layers
    print("\nMode           mean ms  speedup   QKV saved  Proj saved  MLP saved   output RMSE")
    report = {}
    for mode, s in stats.items():
        mean = statistics.mean(s["times"])
        savings = [1 - r/total for r in s["rows"]]
        rmse = math.sqrt(s["sq"]/s["elements"])
        print(f"{mode:14} {mean:8.3f} {baseline/mean:7.2f}x {savings[0]:10.2%} {savings[1]:10.2%} {savings[2]:10.2%} {rmse:13.6g}")
        report[mode] = dict(mean_ms=mean, speedup=baseline/mean,
                            p95_ms=sorted(s["times"])[math.ceil(.95*processed)-1],
                            row_savings=savings, rmse=rmse, max_error=s["max_error"])
    args.output.write_text(json.dumps(dict(upstream=rev, torch=torch.__version__,
        device=str(device), frames=processed, tokens=grid**2, layers=args.layers,
        dim=args.dim, heads=args.heads, threshold=args.threshold, random_weights=True,
        weight_initialization="explicit kaiming_uniform and fan-in uniform bias",
        scope="transformer blocks only",
        controller_count={m: (1 if m.startswith("shared_") else 3 * args.layers if m.startswith("four_") else 0) for m in pipes},
        results=report), indent=2))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
