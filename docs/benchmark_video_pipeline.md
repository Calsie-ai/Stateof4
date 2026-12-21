# Opt-in real-video pipeline benchmark (development)

Run this on your own machine with NumPy, PyTorch and OpenCV already
installed. It uses real local video frames, a seeded random-weight
nonoverlapping Conv2d patch projection and one MultiheadAttention layer.
No pretrained model, network API or downloads are used. This intentionally
tests computation with identical model weights, not semantic recognition.

Windows CMD (local CUDA machine, explicitly opt in to substantial work):

```cmd
set PYTHONPATH=src
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --dim 128
```

A file picker opens when no --video path is provided. Alternatively supply
`--video "C:\Users\sajan\Videos\sample.mp4"`. Use --device cpu if CUDA
is unavailable, or start with --frames 60. The default resolution is
518x518, patch size 14, 1,369 spatial patches. Use --size, --patch,
--dim, --heads, --threads, --stride and --frames to configure the workload.
A large configuration may take considerable time or memory; Ctrl+C stops it.
The runner does not change the installed package.

Seven methods are compared by default (optional device-native modes
are described in [torch_native.md](torch_native.md), and time-dependent
controller modes in [timed_attention.md](timed_attention.md)):

- Native dense patch projection and dense attention.
- Binary threshold reference cache with conservative attention.
- Coupled four-state gate with conservative attention.
- Decoupled threshold gate with conservative attention.
- Binary exact reference cache with conservative attention.
- Decoupled exact gate with conservative attention.
- Decoupled exact gate and adaptive attention (selective opt-in).

Same decoded frame, projection weights, attention weights and dimensions
for each method. Binary baselines omit four-state calculation and metadata
conversion, but use the same patch encoder and attention cache. Matched
binary and decoupled masks are asserted equal when both modes are present.
The optional native_binary_threshold/native_binary_exact controls share the
native four-state refresh and feature paths without temporal calculations;
matched native output parity is also checked.
The video is decoded once, then all policies process each frame in rotating
order. A warmup is discarded before timing. CUDA synchronization is included
for accurate per-method wall time. All pipelines share weights but retain
separate caches; simultaneous cache allocation may affect performance.
No trained model or semantic task is evaluated.

The output is video_pipeline_benchmark.json with per-frame pipeline latency,
patch rows, query rows, K/V rows, feature and attention error, dispatch mode,
speed ratio, RMSE and max logical cache payload. Timing includes patch-to-
attention work (including state estimation, feature gather, transfers,
metadata and output reconstruction) but excludes decoding/resizing, warmup
and error computation. The selected-frame decode/resize timing is reported
separately, excluding skipped decode calls. Cache bytes are logical
persistent payload, not total GPU allocator memory or peak process memory.
Timestamps use nominal FPS, not actual presentation timestamps. The input
is resized to a fixed grid, with no motion compensation. Approximate
thresholds and selective attention can cause feature or output error, and
exact pixel mode can lose reuse on noisy compressed video. No claim of
full-model acceleration, retention, energy or API token savings is implied.
