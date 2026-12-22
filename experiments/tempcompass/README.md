# TempCompass pilot: Stateof4 prompt augmentation

Separate research experiment, using the already downloaded local
`lmms-lab/TempCompass` multiple-choice parquet and extracted MP4s.
No model/API calls, network downloads or training are performed by these scripts.
No benchmark dataset, answers or output artifacts are committed.

## Windows CMD

From the Stateof4-validation root, with `numpy`, `opencv-python`,
`pandas`, `pyarrow` and (for CUDA) the existing CUDA PyTorch installed:

```cmd
set PYTHONPATH=src
python -m unittest discover -s experiments\tempcompass -p test_pilot.py -v
python experiments\tempcompass\prepare.py --out benchmarks\TempCompass\smoke --categories direction --videos-per-category 1 --questions-per-category 1
python experiments\tempcompass\extract.py --out benchmarks\TempCompass\smoke --device cuda
python experiments\tempcompass\prompt.py --out benchmarks\TempCompass\smoke --device cuda
```

Once the smoke run succeeds, the full pilot (20 unique videos, 25 questions):

```cmd
python experiments\tempcompass\prepare.py
python experiments\tempcompass\extract.py --device cuda
python experiments\tempcompass\prompt.py --device cuda
```

The seeded sampler selects four disjoint videos per dimension and a fifth question
from those same videos; original/reversed pairs are not guaranteed. This is
a pilot subset, not the complete official leaderboard. Reuse the same manifest for
comparisons; scripts refuse to overwrite existing runs. Use a fresh --out for a new
sample. No parameter tuning on test answers.

## Matched trial protocol

For each case, run each variant in a fresh chat with the same model/settings.
Use the prompt text and attachments listed in
`prompts_cuda/uploads_local.json` (local paths). Do not upload that manifest or
`answer_key.json` to the model. Upload the specified images in order for B–E;
for A upload the original video if the model interface supports it. A is
not inherently equivalent to an explicit fixed frame budget; the interface may sample video.

- A_video: original video, no additional metadata.
- B_frames: identical uniform original visual frames and timestamps, no metadata.
- C_binary: same frames, target-active/inactive regional counts and target-transition counts.
- D_binary_time: same frames, joint target/pending binary categories plus timing.
- E_stateof4: same frames, four-state categories plus timing.

D and E have identical numerical summaries and timing; only category
representation differs. C collapses pending/settled states to binary target
(not the cache-refresh mask). This deliberately tests presentation/inductive
bias, not information superiority over equivalent binary flags.
All variants use the same official question/options, without answer labels.
The full Stateof4 JSON remains in each evidence folder as an audit artifact;
the prompts use a lossy, fixed-size summary to control context length: eight
time bins, 4x4 regions, joint per-state patch-frame counts, transitions and
global per-state sums of elapsed state age and remaining settling time.
They do not identify objects or measure physical velocity. Motion includes
camera changes. Nominal FPS timestamps may be inaccurate for variable-rate video.
References are resized to at most 768 pixels on the long edge and saved as
JPEG without overlays; extraction uses square 518x518 frames and 14x14 patches.

Record output option letters in `prompts_cuda/predictions.csv`; optional
input token counts and inference latency can be entered if measured. Score:

```cmd
python experiments\tempcompass\evaluate.py --device cuda
```

The scoring report includes per-category accuracy, coverage and common
completed-case accuracy; incomplete responses are not silently dropped as
full results. Invalid nonblank responses score incorrect. Use same model
and fresh sessions with no scoring key or earlier answers. Report the pilot
as exploratory, not official leaderboard performance.

## Extraction timing and CPU comparison

```cmd
python experiments\tempcompass\extract.py --device cpu
python experiments\tempcompass\prompt.py --device cpu
```

CPU and CUDA use the same TemporalGate policy. CUDA uses TorchTemporalGate;
frame upload, gating and synchronization are timed together, device-to-host
conversion separately. Decode, extraction/summary, JPEG output and JSON
serialization are measured separately. A first video pass counts decodable
frames for uniform sampling and is recorded as probe time. Total includes
the probe and serialization; processing FPS excludes them. No warm-up is
excluded, and synchronized GPU timings include launch overhead. Compare
full JSON/summary output before using CPU and GPU evidence interchangeably.
Prompt UTF-8 byte length is recorded, not model token count.
No measured improvement in reasoning, latency or GPU speed is claimed yet.

## Optional local Hugging Face inference

The runner is cache-only: it never downloads or calls an inference API. Use the
same checkpoint for all five modes; each trial starts with a fresh conversation.
SmolVLM2-500M-Video-Instruct is a small pretrained video/multi-image model.
The checkpoint files require approximately 2 GB to download; actual GPU memory
depends on the visual and text context. Existing CUDA PyTorch is reused. Check
that Transformers, torchvision, OpenCV and num2words are installed. The video
baseline uses predecoded original MP4 frames, so TorchCodec is not required.
Do not reinstall CUDA PyTorch just to run this experiment.

From Windows CMD, verify the inputs with no model loading:

```cmd
python experiments\tempcompass\run_hf.py --out benchmarks\TempCompass\smoke --dry-run
python -c "import torch,transformers,torchvision; print(transformers.__version__); print(torchvision.__version__); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory/1024**3)"
```

Only if you approve the download yourself, cache the model:
```cmd
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --exclude "onnx/*"
```

Run the five smoke trials, then score offline:
```cmd
python experiments\tempcompass\run_hf.py --out benchmarks\TempCompass\smoke --device cuda
python experiments\tempcompass\evaluate.py --out benchmarks\TempCompass\smoke --device cuda --predictions benchmarks\TempCompass\smoke\prompts_cuda\hf_smolvlm2_500m_matched\predictions.csv
```

A uses OpenCV to uniformly sample up to eight original frames (4 fps target),
then passes the RGB video array and original time metadata to the model's video
processor, with further sampling disabled. It does not process all original
frames in the model. B–E use the exact same saved JPEGs, with image splitting disabled for all four modes.
This prevents the image processor from converting a single reference into many
visual tiles. The runner checks context capacity (including generation budget)
before inference and does not truncate prompts. Previous tiled results must
not be mixed with this protocol.
Only B–E have matched visual evidence; compare A separately as a native-video
baseline. Token counts include visual placeholder tokens from the processor,
not just metadata text. Latency includes processing and generation with GPU
synchronization, excluding model load and Stateof4 extraction; no warm-up
is excluded. Report separate preprocessing and generation times from
`trials.jsonl`. Hardware, resolved cached model revision and settings are
saved in `config.json`. The runner preserves completed trials, refuses
configuration changes in the same run, and defaults to five new trials
per invocation. Use `--max-trials 125` only for an approved full pilot.
Different models/settings require separate `--run-name` values.
No model runtime or GPU success is claimed before the smoke trial.

### Optional fixed-choice scoring protocol

The smoke run showed that free generation can produce descriptions instead of option letters.
To distinguish formatting failures from option selection, use a separate run name and
`--answer-mode choice` for **all five** methods. The runner reads only the question options,
scores their consistent single-token spellings using the raw next-token logits, and picks
the maximum. Relative probabilities are normalized over these option tokens, not calibrated
confidence. The unrestricted next token and token IDs are logged. This is a separate protocol,
not directly comparable as the same free-generation task; no ground truth is used in inference.
Do not tune scoring using the test answers.

```cmd
python experiments\tempcompass\run_hf.py --out benchmarks\TempCompass\smoke --device cpu --answer-mode choice --run-name hf_smolvlm2_cpu_choice
python experiments\tempcompass\evaluate.py --out benchmarks\TempCompass\smoke --device cuda --predictions benchmarks\TempCompass\smoke\prompts_cuda\hf_smolvlm2_cpu_choice\predictions.csv
```
