# v0.4.0 lightweight validation

Stateof4 is experimental research software, not a validated universal model optimizer.

## Development workspace

For the v0.4.0.dev0 source, 17 unit tests passed; 3 optional PyTorch tests
were skipped because PyTorch was not installed. These tests covered four-state
logic, temporal gating, reconstruction of categorical state deltas, context
formatting and budget guards. The final 0.4.0 promotion changes metadata,
release documentation and this validation note, not the implementation.

## Author-reported Windows validation

Sajan Giri installed the development wheel from GitHub and supplied actual
terminal output showing that on a 518 x 518 synthetic frame with 14 x 14
patches, a changed 140 x 140 region scheduled 100 active patches and 1,269
reusable patches. The InformationExtractor and LLMAdapter produced two
event groups (baseline and transition), exact patch runs, timestamps, and
250 ms remaining transition time in the JSON output.

The author subsequently reported successful completion of the CPU PyTorch
patch-projection smoke test and the controlled dense-vs-selective comparison
using a 4 x 4 synthetic frame, 2 x 2 patches and a nonoverlapping Conv2d.
These two success reports were not accompanied by full terminal logs; the
workspace did not independently execute PyTorch. The optional full PyTorch
unit-test suite remains unverified in the workspace.

## Scope

The tests concern synthetic state and patch-local feature behavior, not
full-model parity, video understanding, latency, GPU memory, energy, or
actual token billing. No new GPU, pretrained-model or paid API runs were
performed for this release. See the integration docs for limitations.
