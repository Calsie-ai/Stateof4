# Lightweight CPU attention benchmark (development)

Run from the repository root in Windows CMD, using an environment where
NumPy and PyTorch are already installed:

```cmd
set PYTHONPATH=src
python experiments\benchmark_attention.py
```

On Linux/macOS: `PYTHONPATH=src python experiments/benchmark_attention.py`.

Default: 64 and 256 tokens, 32-dimensional random features, four heads,
17 frames, three timed repetitions, one CPU thread, and a warm-up pass.
Five scenarios: static, sparse (~7.3% changed), medium (50%), all changed
(100%) and mixed. Exact input changes are seeded and all policies receive
the same features, masks and original attention weights. Cold starts and
scheduled full refreshes are included; post-cold statistics are also recorded.
Method order rotates between repetitions.

The runner compares native dense MultiheadAttention, conservative
TemporalAttention (all queries on change, selective KV projection), and
approximate TemporalAttention (active queries, selective KV projection),
plus adaptive-safe (dense/conservative) and adaptive-fast
(dense/conservative/selective). See [adaptive attention](adaptive_attention.md)
for the provisional thresholds and dispatch rules. It prints summaries and saves `attention_benchmark.json`, including
per-frame counters, error and mean latency, CPU configuration, package and
PyTorch versions. Conservative/adaptive-safe dense parity and selective/adaptive-fast
active-row parity must pass at rtol=1e-5, atol=1e-6. Approximate reused rows need not match.

Measured metrics: mean/median/p95 attention-call latency, cold and post-cold
latency, mean-latency speed ratio, RMSE, max absolute error, relative L2,
mean row cosine, dense-parity checks. Logical counters: Q rows, K/V rows,
query-key pairs per head, full refreshes, pair and K/V row reduction.
Memory accounting: persistent attention K/V/output tensor payload and
additional input temporal metadata bytes, including final and maximum
persistent cache payload during a stream, not peak RAM, actual allocator
capacity, model weights or total memory. Timings include wrapper overhead
and output clones, exclude input preparation, gate and feature extraction.
Short CPU timings vary by system load and implementation/kernel; do not
infer GPU performance or claim whole-model speedups.

This is an attention-only synthetic benchmark with exact refresh masks, not
a demonstration of four-state gate superiority over binary change
detection. It avoids model downloads, paid APIs and GPU work. A separate
video pipeline benchmark should compare dense, conventional binary caching,
four-state gating, and attention reuse on identical videos/models; measure
accuracy or task retention and end-to-end runtime, peak memory and token
counts independently. Larger workloads or pretrained-model testing require
explicit approval. This benchmark is not evidence of physical four-state
storage, lower API token charges or energy savings.
