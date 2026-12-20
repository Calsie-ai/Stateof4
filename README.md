# Stateof4 — Spatiotemporal Logic
 
Author: Sajan Giri.

Experimental research software for representing a binary target together with its transition time, and using temporal persistence to avoid unnecessary visual transformer computation.

## Install

After the initial public release (not yet published):

```sh
pip install stateof4
pip install "stateof4[vision]"
```

For development, from the repository root:

```sh
pip install -e .
```

The core uses only Python's standard library. Vision extras require PyTorch, OpenCV, NumPy and Transformers; install a suitable CUDA-enabled PyTorch build separately if needed.

## Definition

| Symbol | Meaning |
|---|---|
| 0 | Settled zero |
| 1 | Settled one |
| 0− | Pending transition toward zero |
| 1− | Pending transition toward one |

A reference state is represented by `(b, τ)` where `b ∈ {0,1}` represents the target and `τ ≥ 0` is remaining settling time in milliseconds.

```python
from stateof4 import TemporalState, AND
x = TemporalState(1, 100)
print(x.state.value)             # 1-
print(x.advance(100).state.value) # 1
print(AND(x, TemporalState(0)).state.value) # 0 (early resolution)
```

See [theory](docs/theory.md) for formal definitions, the reference gate semantics, and the physical-material hypothesis. The conservative reference gate algebra is a proposed starting point, not a verified reconstruction of earlier experiments.

## Vision application

The existing DINOv2 engine combines camera translation estimation, RGB hysteresis, time-dependent pixel activity, spatial patch gating, attention-level KV reuse, and fallback to native dense inference.

```sh
pip install -e ".[vision]"
stateof4-vision --source traffic.mp4 --display
stateof4-vision --source traffic.mp4 --benchmark --max-frames 60
```

The commands require appropriate video data and may download model weights. No GPU benchmark runs during package installation. The historical Colab script is retained in `experiments/` for reference and must be run deliberately in a suitable environment.

## Evidence and limitations

See [reproduction notes](docs/reproduction.md). The software demonstrates a prototype, not peer-reviewed proof of speedup, memory or energy savings, physical four-state storage, or quantum behavior. Mask-inactive tokens are only candidates for reuse: dense fallback and cache initialization still run all tokens. Cached context can become stale, and parity with a dense model is not ground-truth accuracy.

## License

Licensed under the [MIT License](LICENSE). Third-party dependencies and model weights remain subject to their respective licenses.

## Release status

Alpha v0.1.0. GPU validation, reproducibility evidence, and publication are separate milestones.
