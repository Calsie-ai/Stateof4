# Stateof4 paper reproducibility guide

This guide distinguishes **released software**, **pinned research code**, and **reported observations**. A runnable benchmark is not evidence that its historical timing was reproduced; use the commands below to obtain new results. All large experiments are opt-in and run on the reader's machine. No dataset, model weights, credentials or private paths are committed.

## Publication and version anchors

- Published distribution: https://pypi.org/project/stateof4/0.4.0/ (20 Dec 2026, MIT).
- PyPI verified publishing commit: https://github.com/Calsie-ai/Stateof4/tree/4bb493e498e50c5bf6287e7e43a70c75fae702cb
- Wheel SHA-256: `aca567aec66a8276879bbb9ace23d0a378abed0a0e5776e611f107d0de092b9b`
- Source archive SHA-256: `908ed23cb9cbe725165529e0ae783d8718c393c817ed1c476d7b27dce4cc30dd`
- Development code: https://github.com/Calsie-ai/Stateof4/tree/4c9637d425603964572b5579d125eb9aebd36555 (0.5.0.dev0; not published to PyPI).
- TempCompass corrected free-generation smoke source: https://github.com/Calsie-ai/Stateof4/tree/da5030ff48efd0117e81a58d637853f0539553be
- TempCompass choice-scoring source: https://github.com/Calsie-ai/Stateof4/tree/214b9fa99a99c566fb221a2c17640d3451a341bb (mode added; no real inference result yet reported).
- Upstream Eventful Transformer source: https://github.com/wision-lab/eventful-transformer/tree/141981daeb332025f58e54bc527c694725ea1479
- Frozen SmolVLM2 checkpoint revision: https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad

The exact historical commit for many author-reported performance runs was not retained in the terminal excerpts. The pinned code anchors are therefore reproduction starting points, not claims that every historical measurement used those exact commits.

## 1. Released package quick check (lightweight)

Windows CMD, preferably in an isolated environment with Python 3.10 or later:

```cmd
python -m pip install "stateof4[gate]==0.4.0"
python -c "from importlib.metadata import version; print(version('stateof4'))"
python -c "from stateof4 import TemporalState,AND; print(TemporalState(1,100).state.value,TemporalState(1,100).advance(100).state.value,AND(TemporalState(1,100),TemporalState(0)).state.value)"
python -c "import numpy as np; from stateof4 import TemporalGate; g=TemporalGate(); f=np.zeros((518,518,3),dtype=np.uint8); g.update(f,0); f[:140,:140]=255; r=g.update(f,33.33); print(r.active_tokens,r.reusable_tokens)"
```

Expected state output: `1- 1 0`. Expected scheduled patch counts: `100 1269`. These are correctness checks, not measured throughput. Do not install the dev-only modules from the v0.4.0 PyPI release.

## 2. Pinned development source

Use a new checkout to avoid overwriting local work. Install appropriate optional dependencies independently if missing; do not blindly reinstall GPU PyTorch.

```cmd
git clone https://github.com/Calsie-ai/Stateof4.git Stateof4-paper-repro
cd Stateof4-paper-repro
git checkout 4c9637d425603964572b5579d125eb9aebd36555
set PYTHONPATH=src
python -m unittest discover -s tests -v
python experiments\benchmark_decoupled.py
```

On Linux/macOS use `export PYTHONPATH=src`. Review skipped tests, log versions, and save `decoupled_benchmark.json`. The toy benchmark checks reference mask parity and exact patch features.

## 3. Controlled CPU attention benchmark

Requires NumPy and compatible PyTorch; no pretrained weights or GPU.

```cmd
python experiments\benchmark_attention.py
```

Save `attention_benchmark.json`. The current script supports adaptive policies as well as dense, conservative and selective. See [benchmark documentation](https://github.com/Calsie-ai/Stateof4/blob/4c9637d425603964572b5579d125eb9aebd36555/docs/benchmark_attention.md). Default parameters are not assumed to match every historical run. Use multiple independent repeats and capture timing variation.

## 4. Real-video computation benchmark (opt-in substantial GPU or CPU work)

Select a video you have permission to use. Record its SHA-256 and licensing, the complete command and dimensions, source frame rate, video preprocessing, device/driver and actual code commit. Identical frames and seeded random model weights must be passed to all policies. This is not a pretrained semantic evaluation.

```cmd
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --video "PATH_TO_YOUR_VIDEO.mp4" --modes dense native_binary_threshold native_decoupled native_binary_packed_threshold native_packed_decoupled native_selective_decoupled native_binary_packed_selective native_packed_selective_decoupled --output video_pipeline_benchmark.json
```

See [video pipeline benchmark](https://github.com/Calsie-ai/Stateof4/blob/4c9637d425603964572b5579d125eb9aebd36555/docs/benchmark_video_pipeline.md). The historical input video is unidentified in the reported summary; using another video is a new experiment. Report latency with synchronization, RMSE, logical pair counts, row counts, peak actual memory if separately measured, and persistent cache bytes. Re-run with matched binary exact controls for any exact-cache claim. The failed compiled-gate run had no working Triton installation and has no completed timing.

## 5. Original Eventful Transformer comparison (opt-in)

Follow [the integration documentation](https://github.com/Calsie-ai/Stateof4/blob/4c9637d425603964572b5579d125eb9aebd36555/docs/eventful_benchmark.md). Start with a five-frame CPU smoke test before local video work:

```cmd
git clone https://github.com/wision-lab/eventful-transformer.git ..\eventful-transformer
git -C ..\eventful-transformer checkout 141981daeb332025f58e54bc527c694725ea1479
python experiments\benchmark_eventful.py --upstream ..\eventful-transformer --device cpu --synthetic --frames 5 --size 56 --dim 32 --layers 1
```

Subsequently, with separately approved resources:
```cmd
python experiments\benchmark_eventful.py --upstream ..\eventful-transformer --device cuda --frames 300 --output shared_eventful_benchmark.json
```

Preserve the actual non-degenerate initialization and all threshold sweep results; compare speed/error trade-offs, not only one threshold.

## 6. TempCompass pilot (local data, opt-in inference)

Follow [TempCompass experiment README](https://github.com/Calsie-ai/Stateof4/blob/214b9fa99a99c566fb221a2c17640d3451a341bb/experiments/tempcompass/README.md). Obtain the dataset through its [dataset source](https://huggingface.co/datasets/lmms-lab/TempCompass) subject to its terms, and separate answer data from all model inputs. Put the multiple-choice parquet at `benchmarks/TempCompass/multi-choice/test-00000-of-00001.parquet` and extracted MP4s under `benchmarks/TempCompass/videos/`.

```cmd
git checkout 214b9fa99a99c566fb221a2c17640d3451a341bb
set PYTHONPATH=src
python -m unittest discover -s experiments\tempcompass -p "test*.py" -v
python experiments\tempcompass\prepare.py --out benchmarks\TempCompass\paper_smoke --categories direction --videos-per-category 1 --questions-per-category 1 --seed 20261222
python experiments\tempcompass\extract.py --out benchmarks\TempCompass\paper_smoke --device cuda
python experiments\tempcompass\prompt.py --out benchmarks\TempCompass\paper_smoke --device cuda
python experiments\tempcompass\run_hf.py --out benchmarks\TempCompass\paper_smoke --dry-run
```

For the recorded CPU free-generation protocol, pin the cached checkpoint. Only download it if you authorize roughly 2 GB of model weights. Transformers, torchvision, OpenCV and num2words are required. The runner is cache-only.

```cmd
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --exclude "onnx/*"
python experiments\tempcompass\run_hf.py --out benchmarks\TempCompass\paper_smoke --device cpu --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --run-name hf_cpu_free
python experiments\tempcompass\evaluate.py --out benchmarks\TempCompass\paper_smoke --device cuda --predictions benchmarks\TempCompass\paper_smoke\prompts_cuda\hf_cpu_free\predictions.csv
```

There were GPU VRAM and decoder/tiling failures in earlier runs. Do not mix those partial runs with the corrected smoke, nor combine free-generation and choice-scoring outputs. The later choice protocol uses `--answer-mode choice --run-name hf_cpu_choice` and a separate scoring CSV. Its results are pending. The full pilot uses default prepare settings (20 clips, 25 questions, 125 trials across modes) with a fresh output directory and an explicit trial limit. This is an exploratory sample, not the official full benchmark score. The GPU extraction code uses nominal frame timestamps; reproduce with the same source data and note variable-rate limitations.

## 7. Artifact checklist for publication

Capture per run: dates/time zone, complete command, `git rev-parse HEAD`, dirty-worktree status, Python, package versions, OS, CPU, RAM, GPU/driver, model revision and SHA-256, upstream source revision, dataset revision, input video hash and frame range, random seeds, preprocessing settings, timing boundaries, repetitions and per-frame metrics. Retain raw JSON/CSV and standard output, including failed runs. Save manifests and prompts, but never give the answer key to inference. Strip local personal paths and secrets; do not redistribute copyrighted videos, model weights or restricted data. If publicly sharing a result, document source/permissions and archive the raw machine-generated artifact with an immutable checksum.

The values in [reported_results.csv](evidence/reported_results.csv) were transcribed from repository documentation and author terminal reports. They are not a replacement for raw JSON. [Evidence notes](evidence/README.md) identify outstanding provenance. Once originals are provided, add immutable artifact checksums and rerun matched baselines on fixed inputs and multiple independent repeats. Do not infer peer-reviewed proof from a package release or source link.
