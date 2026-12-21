"""Tiny deterministic NumPy-only test of decoupled cache refresh.

No video input, neural-network runtime, GPU, or external data required.
This is a patch-local numerical example, not an inference speed benchmark.
"""
import json
from pathlib import Path
import numpy as np
from stateof4 import TemporalGate

GRID = 2
PATCH = 2
N = GRID * GRID
DT = 33
PERSISTENCE = 250
MAX_AGE = 500
THRESHOLD = 18
MIN_FRACTION = .06


def patches(frame):
    return frame.reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(N, -1)


def frames():
    for i, level in enumerate((0, 100, 110, 110, 110, 110, 110, 120, 120, 120,
                               120, 120, 0, 0, 0, 0, 0, 0, 0, 0)):
        frame = np.zeros((GRID * PATCH, GRID * PATCH), dtype=np.uint8)
        frame[:PATCH, :PATCH] = level
        if i >= 4:
            frame[0, 2] = 1
        yield frame


def run():
    gates = {name: TemporalGate(4, PATCH, persistence_ms=PERSISTENCE,
        max_reuse_ms=MAX_AGE, refresh_policy=name)
        for name in ("coupled", "decoupled", "decoupled_exact")}
    methods = ("dense", "binary_threshold", *gates)
    weights = np.random.default_rng(7).normal(size=(PATCH * PATCH, 3))
    caches = {name: np.zeros((N, 3)) for name in methods}
    metrics = {name: {"computed_rows": 0, "pending_reused_rows": 0, "squared_error": 0.,
                      "max_abs_error": 0., "frames": []} for name in methods}
    binary_ref = None
    age = np.zeros(N)
    for i, frame in enumerate(frames()):
        dt = 0 if i == 0 else DT
        rows = patches(frame)
        dense = rows.astype(float) @ weights / 255.
        if binary_ref is None:
            binary_ref = rows.copy()
            binary_mask = np.ones(N, dtype=bool)
        else:
            age += dt
            drift = (np.abs(rows.astype(np.int16) - binary_ref.astype(np.int16))
                     > THRESHOLD).mean(axis=1) >= MIN_FRACTION
            binary_mask = drift | (age >= MAX_AGE)
            binary_ref[binary_mask] = rows[binary_mask]
            age[binary_mask] = 0
        observed = {name: gate.update(frame, dt) for name, gate in gates.items()}
        # A matched binary threshold policy must schedule exactly the same
        # work as decoupled threshold mode; four-state metadata is additional.
        np.testing.assert_array_equal(binary_mask, observed["decoupled"].active_mask.ravel())
        for result in observed.values():
            np.testing.assert_array_equal(result.states, observed["coupled"].states)
            np.testing.assert_array_equal(result.remaining_ms, observed["coupled"].remaining_ms)
        masks = {"dense": np.ones(N, dtype=bool), "binary_threshold": binary_mask,
                 **{name: result.active_mask.ravel() for name, result in observed.items()}}
        for name, mask in masks.items():
            caches[name][mask] = rows[mask].astype(float) @ weights / 255.
            error = caches[name] - dense
            m = metrics[name]
            computed = int(mask.sum())
            m["computed_rows"] += computed
            m["squared_error"] += float((error ** 2).sum())
            m["max_abs_error"] = max(m["max_abs_error"], float(np.abs(error).max()))
            result = observed.get(name)
            pending_reused = 0 if result is None else int(((result.remaining_ms.ravel() > 0) & ~mask).sum())
            m["pending_reused_rows"] += pending_reused
            m["frames"].append({"frame": i, "computed_rows": computed,
                                "active_mask": mask.tolist(),
                                "states": None if result is None else result.states.ravel().tolist(),
                                "remaining_ms": None if result is None else result.remaining_ms.ravel().tolist()})
        np.testing.assert_allclose(caches["decoupled_exact"], dense, atol=1e-12, rtol=1e-12)

    total = metrics["dense"]["computed_rows"]
    print("Policy                  computed / total   reuse     RMSE     pending reuse")
    for name, m in metrics.items():
        m["total_rows"] = total
        m["reuse_fraction"] = 1 - m["computed_rows"] / total
        m["rmse"] = (m.pop("squared_error") / (total * 3)) ** .5
        print(f'{name:23s} {m["computed_rows"]:4d} / {total:4d}      '
              f'{m["reuse_fraction"]:6.1%}  {m["rmse"]:8.5f}     {m["pending_reused_rows"]:4d}')
    report = {"scope": "synthetic patch-local linear features; counts not timing",
              "state_timeline_parity": True, "binary_threshold_mask_parity": True,
              "decoupled_exact_feature_parity": True, "methods": metrics}
    Path("decoupled_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("State timeline, matched binary masks and exact cached feature parity: PASS")


if __name__ == "__main__":
    run()
