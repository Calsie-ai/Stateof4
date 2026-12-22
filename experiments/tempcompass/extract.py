"""Extract all decoded frames, select uniform reference frames, save temporal evidence.

CUDA uses the existing TorchTemporalGate; download nothing and invoke no model.
The complete JSON archive is retained separately from the bounded prompt summaries.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from prepare import read_json, write_json
from stateof4 import GateResult, InformationExtractor, LLMAdapter, TemporalGate, TorchTemporalGate

LABELS = np.array(["0", "1", "0-", "1-"])


def sample_indices(n, count):
    if n < 1 or count < 1:
        raise ValueError("positive frame count and sample count required")
    return sorted(set(np.linspace(0, n-1, min(n, count), dtype=int).tolist()))


class Summary:
    """Bounded 4x4 spatial count grid across equal frame-index time bins."""
    def __init__(self, shape, nframes, bins=8, regions=4):
        self.shape = shape
        self.nframes = nframes
        self.bins = min(bins, nframes)
        self.regions = regions
        y, x = np.indices(shape)
        self.region = (y * regions // shape[0] * regions + x * regions // shape[1]).ravel()
        self.records = [dict(frames=0, first_ms=None, last_ms=None,
                             counts=np.zeros((regions**2, 4), dtype=np.int64),
                             transitions=np.zeros((4, 4), dtype=np.int64),
                             age_sum=np.zeros(4), remaining_sum=np.zeros(4))
                        for _ in range(self.bins)]
        self.prev = None
        self.since = None

    def update(self, index, timestamp_ms, codes, remaining):
        c = np.asarray(codes).ravel().astype(np.int64)
        r = np.asarray(remaining).ravel()
        if c.size != self.region.size or r.size != c.size or (c < 0).any() or (c > 3).any():
            raise ValueError("invalid categorical snapshot")
        record = self.records[min(index*self.bins//self.nframes, self.bins-1)]
        if self.prev is None:
            self.since = np.full(c.shape, timestamp_ms)
        else:
            changed = c != self.prev
            transition = self.prev[changed]*4+c[changed]
            record["transitions"] += np.bincount(transition, minlength=16).reshape(4,4)
            self.since[changed] = timestamp_ms
        if not record["frames"]:
            record["first_ms"] = timestamp_ms
        record["last_ms"] = timestamp_ms
        record["frames"] += 1
        record["counts"] += np.bincount(self.region*4+c, minlength=self.regions**2*4).reshape(-1,4)
        record["age_sum"] += np.bincount(c, weights=timestamp_ms-self.since, minlength=4)
        record["remaining_sum"] += np.bincount(c, weights=r, minlength=4)
        self.prev = c.copy()

    def export(self):
        bins = []
        for b in self.records:
            bins.append(dict(frames=b["frames"], start_ms=round(b["first_ms"], 3),
                end_ms=round(b["last_ms"], 3), counts=b["counts"].tolist(),
                transitions=b["transitions"].tolist(),
                state_age_sum_ms=np.round(b["age_sum"],3).tolist(),
                countdown_sum_ms=np.round(b["remaining_sum"],3).tolist()))
        return dict(regions=[self.regions, self.regions], patch_grid=list(self.shape),
                    bins=bins)


def extract_clip(path, out, device, size, patch, reference_count, bins):
    import cv2
    torch = None
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; choose --device cpu")
        gate = TorchTemporalGate(size, patch, device="cuda")
    else:
        gate = TemporalGate(size, patch)
    out.mkdir(parents=True, exist_ok=True)

    def open_capture():
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {path}")
        return cap

    # Count actual decodable frames, rather than trusting container frame count.
    start = time.perf_counter()
    cap = open_capture()
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Invalid nominal FPS")
        n = 0
        while cap.grab():
            n += 1
    finally:
        cap.release()
    probe_ms = (time.perf_counter()-start)*1000
    wanted = set(sample_indices(n, reference_count))
    summary = Summary(gate.grid_shape, n, bins=bins)
    extractor = InformationExtractor()
    observations, references = [], []
    timing = dict(decode_resize_ms=0., gate_and_transfer_ms=0., host_copy_ms=0.,
                  information_summary_ms=0., image_write_ms=0.)
    cap = open_capture()
    start = time.perf_counter()
    try:
        for i in range(n):
            t = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Decode count changed at frame {i}; no partial clip scored")
            rgb = cv2.cvtColor(cv2.resize(frame,(size,size),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            timing["decode_resize_ms"] += (time.perf_counter()-t)*1000
            timestamp = i*1000./fps
            dt = 0. if i == 0 else 1000./fps
            t = time.perf_counter()
            if device == "cuda":
                result = gate.update(torch.from_numpy(rgb).to("cuda"), dt)
                torch.cuda.synchronize()
            else:
                result = gate.update(rgb, dt)
            timing["gate_and_transfer_ms"] += (time.perf_counter()-t)*1000
            t = time.perf_counter()
            if device == "cuda":
                codes = result.state_codes.cpu().numpy()
                result = GateResult(result.active_mask.cpu().numpy(), LABELS[codes],
                                    result.remaining_ms.cpu().numpy(), result.cache_age_ms.cpu().numpy())
            else:
                codes = np.zeros(result.states.shape, dtype=np.uint8)
                for j,label in enumerate(LABELS):
                    codes[result.states == label] = j
            timing["host_copy_ms"] += (time.perf_counter()-t)*1000
            t = time.perf_counter()
            observations.append(extractor.update(result, timestamp))
            summary.update(i, timestamp, codes, result.remaining_ms)
            timing["information_summary_ms"] += (time.perf_counter()-t)*1000
            if i in wanted:
                t = time.perf_counter()
                name = f"frame_{i:06}.jpg"
                # Original aspect and pixels, no activity overlays. Limit long edge.
                h,w = frame.shape[:2]
                scale = min(1.,768/max(h,w))
                if scale < 1:
                    frame = cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(out/name),frame,[cv2.IMWRITE_JPEG_QUALITY,92]):
                    raise RuntimeError("Failed to write visual reference")
                references.append(dict(file=name, frame=i, timestamp_ms=round(timestamp,3)))
                timing["image_write_ms"] += (time.perf_counter()-t)*1000
        if cap.grab():
            raise RuntimeError("video has more frames than probe")
    finally:
        cap.release()
    processing_ms = (time.perf_counter()-start)*1000
    t = time.perf_counter()
    context = LLMAdapter().prepare(observations)
    (out/"full_temporal.json").write_text(context.text,encoding="utf-8")
    write_json(out/"summary.json",summary.export())
    serialization_ms = (time.perf_counter()-t)*1000
    report = dict(device=device, frames=n, fps=fps, size=size, patch=patch,
                  probe_ms=probe_ms, processing_ms=processing_ms,
                  serialization_ms=serialization_ms, processing_fps=n/(processing_ms/1000),
                  total_ms=probe_ms+processing_ms+serialization_ms,
                  full_json_bytes=len(context.text.encode("utf-8")), references=references, **timing)
    write_json(out/"report.json",report)
    print(f"{out.name}: {n} frames | {report['processing_fps']:.1f} processing FPS | {report['full_json_bytes']} JSON bytes | {report['total_ms']:.1f} ms total",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("benchmarks/TempCompass/pilot"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--size",type=int,default=518)
    p.add_argument("--patch",type=int,default=14)
    p.add_argument("--reference-frames",type=int,default=8)
    p.add_argument("--bins",type=int,default=8)
    args = p.parse_args()
    if min(args.size,args.patch,args.reference_frames,args.bins)<1 or args.size%args.patch:
        p.error("positive dimensions/counts and divisible size required")
    manifest=read_json(args.out/"manifest.json")
    target=args.out/f"evidence_{args.device}"
    if target.exists():
        raise SystemExit(f"{target} already exists; use a fresh run or remove it manually")
    target.mkdir(parents=True)
    for alias,path in manifest["clips"].items():
        extract_clip(Path(path),target/alias,args.device,args.size,args.patch,args.reference_frames,args.bins)
    print(f"Extraction complete: {target}")


if __name__=="__main__":
    main()
