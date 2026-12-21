# Packed projection and opt-in compiled gate

These experimental modes preserve the model weights and refresh policy.
PackedTemporalAttention uses one QKV linear projection when queries and
keys/values use the same rows, or one KV plus one Q projection otherwise.
It reduces projection calls, not attention pairs, and does not guarantee
a fused GPU kernel. Conservative and selective still have their previous
accuracy characteristics. Float rounding may differ.

CompiledTorchTemporalGate gives the fixed-shape native state/reference
update to torch.compile. It does not compile patch gathering, attention
or the entire pipeline. A supporting local compiler is required; there
is no silent eager fallback. Compile time is not part of the benchmark
and changing shape or elapsed-time values may trigger recompilation.
Do not install new compiler tooling automatically.

## Matched video experiment (Windows CMD)

Run from the repository root, using the same video and settings as before:

```cmd
set PYTHONPATH=src
python -m unittest discover -s tests -v
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --modes dense native_binary_threshold native_decoupled native_binary_packed_threshold native_packed_decoupled native_selective_decoupled native_binary_packed_selective native_packed_selective_decoupled --output packed_video_benchmark.json
```

Optional, potentially slow first-time compilation on the user's machine:

```cmd
python experiments\benchmark_video_pipeline.py --device cuda --frames 300 --modes dense native_binary_packed_selective native_packed_selective_decoupled native_compiled_packed_selective_decoupled --output compiled_video_benchmark.json
```

The script checks matched masks, row counts and numerical outputs outside
the timed region, and checks compiled gate state and timers against eager
packed when both modes are selected. Compare only equal-policy rows:
binary packed versus four-state packed isolates state tracking, while
eager versus compiled packed tests compiler overhead reduction. These
modes do not by themselves establish that four-state logic makes better
decisions than a binary cache. The benchmark is a real-video,
random-weight patch projection and single attention layer, not an
end-to-end pretrained model or semantic accuracy test.
