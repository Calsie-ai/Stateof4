# Information extraction and LLM integration

Stateof4 is a general-purpose spatiotemporal information processing library.
The five-module architecture is the project baseline:

| Module | Purpose |
| --- | --- |
| TemporalState | Four-state representation of time and transitions |
| TemporalGate | Identify relevant spatial and temporal changes |
| TorchPatchEncoder | Avoid redundant patch computation |
| InformationExtractor | Extract and compress temporal events |
| LLMAdapter | Deliver compact, optionally externally annotated information to AI models |

## Extract a stream

```python
import numpy as np
from stateof4 import TemporalGate, InformationExtractor, LLMAdapter

gate = TemporalGate(8, 4, persistence_ms=100)
extractor = InformationExtractor()
frame = np.zeros((8, 8, 3), dtype=np.uint8)
observations = [extractor.update(gate.update(frame, 0), timestamp_ms=0)]
frame[:4, :4] = 255
observations.append(extractor.update(gate.update(frame, 33.33), timestamp_ms=33.33))
context = LLMAdapter().prepare(
    observations,
    question="Which patches changed?",
)
print(context.text)
```

Install NumPy via the gate extra (`pip install "stateof4[gate]"` once the
corresponding version is published). No pretrained models, GPU, API keys
or network requests are needed. An existing TorchPatchEncoder consumer can
feed its `EncodedFrame.gate` instead of calling another gate. Each extractor
belongs to one stream; reset it whenever that stream or its gate is reset.

## Representation and timing

The initial observation contains a full categorical baseline. Later observations
contain only patches whose state changed since the preceding observation.
Patches sharing prior state, new state, observed prior-state duration and
remaining transition time are grouped into half-open row-major runs
`[start, end)`. A run represents exact patch indices; it is not an object
bounding box. A flat index i maps to row i // grid_width and column
i % grid_width; multiply coordinates by the gate patch size for pixel regions.

A transition timestamp is the time of observation, not a measured physical
transition instant. The previous duration measures time since that state was
first observed. Remaining time is captured at a state change, not a continuous
timer history. Each frame also stores the active patch runs scheduled by the
gate, including initialization, drift, and refresh work. A scheduled refresh
is not necessarily a motion event or proof of executed model computation.

Given the first baseline and all subsequent deltas in order, the categorical
state grid can be reconstructed at each observation. This encoding does not
preserve original pixels, unobserved transitions, continuous timer values,
or semantic features. Compact runs are not guaranteed to be smaller for
every activity pattern. The extractor only retains the previous state and
its observed onset time; storing observation history is the caller's choice.

## Deliver contextual data to a language model

`LLMAdapter.prepare` consumes a complete ordered stream beginning at frame
zero and returns an immutable LLMContext. It creates compact JSON with the
schema identifier, grid geometry, state legend, patch runs, timestamps and
question. It performs no provider-specific requests.

Optional external semantic labels supplied by a vision model or application
can be attached by frame index:

```python
context = LLMAdapter().prepare(
    observations,
    annotations={1: "External vision model reports motion in upper-left region"},
    question="Summarize the temporal changes.",
    max_chars=5000,
)
messages = context.to_messages()
# Pass messages to the model of your choice using your own client.
```

Annotations are unverified caller-supplied evidence, never automatically
inferred by the adapter. Four-state activity is not object identity. A user
can supply their own model tokenizer as `LLMAdapter(token_counter=...)`.
Then `max_tokens` can enforce a budget for the serialized JSON text.
Character and token limits fail explicitly on overflow rather than silently
discarding events. Token counts exclude system-message and provider framing
overhead. For long streams, segment upstream and begin each segment with a
new matching baseline. There is no claim of reduced billed tokens, semantic
parity, or model inference speedup without a separate benchmark.

The package provides local data formatting, not a universal transformer
adapter or a hosted LLM service. It does not execute queries in the JSON.
