# Reproduction protocol

## Existing sources

- `src/stateof4/vision.py`: standalone video engine provided by the researcher, adapted only for an installable CLI and honest mask-inactive reporting.
- `experiments/appletoapple_vit_token_counts.py`: historical Colab export, with the private notebook URL omitted. Contains sequential exploratory experiments and optional model downloads, not a single clean benchmark harness.

## Reproduce the dense-versus-gated comparison

Record OS, Python, PyTorch, Transformers, OpenCV, CUDA/driver, GPU, model revision, input video SHA-256, source frame rate, frame limit and actual command. Use the same video and identical model settings for both paths.

```sh
stateof4-vision --source traffic.mp4 --benchmark --max-frames 60
```

The existing A/B routine times inference on preloaded frames (not decoding and display), includes gating overhead for the gated path, and measures top-1 label agreement with the dense baseline. It does not measure ground-truth accuracy. Record multiple runs and report timing variation; preserve original raw output. Do not run the full historical Colab script without reviewing its dependency and resource requirements.

The legacy benchmark's average active-token metric is a gate-mask count rather than actual executed sparse tokens. The standalone display likewise reports identified active patches; a dense fallback still processes all patches. True compute accounting should count zero fresh transformer patch tokens for idle-skip, all 1,369 for dense/cache-init and active patch tokens for sparse KV. Also account for CLS, full patch embeddings, cache memory, and attention context. Cache alignment and refresh still need evaluation, especially for moving cameras.

The provided screenshot showed an operational dense-fallback frame with 1,037 active patches out of 1,369, 3.4 instantaneous FPS and 33.7% classification confidence. This is a single frame demonstration, not a controlled speedup or accuracy result.

## CPU-only reference tests

```sh
PYTHONPATH=src python -m unittest discover -s tests
```

These checks validate the new reference state API, not the vision engine or physical hypothesis.
