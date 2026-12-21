# Comparing against the original Eventful Transformer

This optional integration uses the authors' original ICCV 2023 implementation,
not a reimplementation of their attention. See [paper](https://arxiv.org/abs/2308.13494)
and [upstream code](https://github.com/wision-lab/eventful-transformer) by Matthew
Dutson, Yin Li and Mohit Gupta (upstream MIT license). Upstream code is fetched
separately by the user, not bundled with Stateof4.

## Windows CMD

From the Stateof4-validation checkout, clone a separate pinned upstream version:

```cmd
git clone https://github.com/wision-lab/eventful-transformer.git ..\eventful-transformer
git -C ..\eventful-transformer checkout 141981daeb332025f58e54bc527c694725ea1479
set PYTHONPATH=src
python -c "import torch, torchvision, matplotlib; print('Dependencies ready')"
python experiments\benchmark_eventful.py --upstream ..\eventful-transformer --device cpu --synthetic --frames 5 --size 56 --dim 32 --layers 1
```

If the import check fails, diagnose the missing package before installing or
upgrading anything. The smoke test validates compatibility without models,
GPU execution or video. Then select the same local video:

```cmd
python experiments\benchmark_eventful.py --upstream ..\eventful-transformer --device cuda --frames 300
```

This first run uses 256 tokens and two blocks. A larger 1369-token comparison
can be requested explicitly using `--size 518`. The original EventfulBlock
keeps quadratic attention buffers, so memory may limit large experiments.

## Experimental design

All modes share identical fixed random-weight patch embeddings and
Transformer weights. The upstream CountedLinear layers start with zero
weights for checkpoint loading; the benchmark explicitly initializes them
once with Kaiming-uniform weights and fan-in-scaled biases before copying
to each mode. A dense non-identity sanity check rejects a degenerate stack.
Results from the earlier zero-initialized benchmark are invalid for
computational/accuracy conclusions. Original Block (dense), original EventfulBlock with
TokenNormThreshold at three uniform thresholds (0.75x, 1x and 1.5x), and two
Stateof4 variants run on identical inputs. The four-state variant replaces
only the three rowwise selection policies in each original EventfulBlock.
The upstream query/key score updates and attention-value accumulator are
unchanged. Each policy observes the current layer input and compares
frame-to-frame feature movement using a high/low motion threshold with a
250 ms settling interval. Reference error still comes from the original
gate, so gradual drift is not lost.

`four_equal` computes all states but uses a uniform threshold, as a
matched overhead control. Its scheduled row counts and output must agree
with `binary`. `four_adaptive` tests heuristic threshold multipliers
by state: 0 = 1.5, 1 = 1, 0- = 1.25, 1- = 0.75. These are experimental,
not learned or claimed optimal. Compare against all three uniform thresholds
at comparable RMSE, not merely a single threshold. A state describes
feature motion, not semantic object presence.

Timings include gates, caches, attention, MLP and input/output snapshot
copies, but exclude shared patch embedding, decode, resize and comparisons.
The count columns report scheduled QKV/projection/MLP token rows, not
wall-time, FLOPs or attention-pair savings. Output RMSE is relative to the
dense block stack and cannot establish task accuracy. The experiment uses
random weights and does not reproduce the paper's dataset results. Actual
recognition testing requires trained weights and labeled data, deliberately
excluded from this initial validation.

## Shared temporal controller experiment

Two new modes observe the normalized input to the first QKV gate once
per frame and precompute per-token thresholds once. All subsequent gates
read the same state/timer-derived thresholds, while keeping their own
original reference error and selection indices. There is one controller
instead of three per block, but no removal of local error checks. This
assumes token positions and shapes remain aligned (no pooling, windowing
or adaptive token sampling in this benchmark). Later-layer temporal
dynamics may differ from input motion; this is a heuristic, not a claim
of equivalent decisions to per-layer four-state gating.

- `shared_equal`: uniform thresholds, isolates remaining shared-state cost;
  must match binary outputs and scheduled row counts.
- `shared_adaptive`: same state multipliers as `four_adaptive`, applied
  using the shared input state; compare error and savings against both
  binary threshold sweep and local four-state alternatives.

Run the five-frame CPU smoke first as before (now eight modes).
For the matched GPU experiment use identical video/dimensions as earlier:

```cmd
python experiments\benchmark_eventful.py --upstream ..\eventful-transformer --device cuda --frames 300 --output shared_eventful_benchmark.json
```

Controller counts are recorded in the report. This is a controlled
architecture comparison, not a GPU operator profile; profiling selected
modes separately is a future diagnostic step.
