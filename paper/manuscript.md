# Stateof4: Explicit Temporal Transitions for Spatial Activity Gating and Video Understanding

**Sajan Giri**

Research software and exploratory experimental report | Draft v0.1 | 22 December 2026

Code: [Calsie-ai/Stateof4](https://github.com/Calsie-ai/Stateof4) | Software: [stateof4 0.4.0 on PyPI](https://pypi.org/project/stateof4/0.4.0/)

## Abstract

Video streams contain temporal redundancy, but detecting change alone does not describe whether activity is beginning, persisting, ending, or settled. Stateof4 represents a binary target together with remaining transition time, exposing four categorical conditions: settled inactivity (0), settled activity (1), pending inactivity (0-), and pending activity (1-). We present an open-source Python implementation that separates spatial activity estimation, feature-cache refresh, temporal event extraction, and downstream model integration. A deterministic synthetic patch example schedules 100 of 1,369 patches after a localized change (92.70% eligible for reuse). In a documented toy feature-cache comparison, decoupled exact refresh computes 11 of 80 rows with zero reported feature RMSE; threshold-based decoupling matches an equivalent binary cache. Author-reported local random-weight benchmarks show that reduced logical attention work can yield speedups on repetitive inputs, but four-state bookkeeping can be slower than matched binary policies. A one-question TempCompass smoke experiment with SmolVLM2-500M completed all five input variants; none answered correctly, and temporal JSON increased the input from 757 visual-frame tokens to 4,252 tokens. These results establish implementation feasibility and motivate better spatial representations, not universal acceleration or improved semantic understanding. The published library, pinned source code, documented protocols, and clearly identified reported observations provide a starting point for independent replication.

**Keywords:** temporal state; spatial gating; transition countdown; feature caching; video understanding; reproducibility; vision transformers

## 1. Introduction

Video models often process highly similar consecutive observations. A conventional change mask can decide whether feature rows should be recomputed, but the mask does not by itself distinguish a new transition from a persistent or ending event. We investigate whether explicit transition timing is useful for representing temporal information and, separately, for making computational decisions. The distinction matters: preserving additional metadata does not automatically reduce compute, memory or answer error.

Stateof4 is a classical, software-level state representation, not a new numerical base, hardware cell, quantum mechanism or proof of reduced energy. Its intended benefit is an explicit interface between observation history and downstream computation. Four labels alone can be represented in two bits; the continuous or discretized timer, reference pixels, and caches are additional data. Any information-equivalent binary representation with a transition flag and timer can encode the same state.

We make four contributions: (1) a documented reference countdown and conservative Boolean algebra; (2) a spatially indexed temporal gate whose state tracking can be separated from cache validity; (3) an open implementation of patch, attention and information adapters with matched binary controls; and (4) an exploratory report including negative results, a pinned software release, and runnable experimental protocols. Our central research question is whether the temporal state can enable better computational or perceptual decisions than equally informed conventional binary policies.

## 2. Related work

Temporal templates predate this project. Bobick and Davis [1] encode motion occurrence and temporal recency in spatial images for action recognition. Their motion-history images motivate a spatially aligned representation; Stateof4 adds an explicit target/settling distinction and countdown interface rather than claiming novelty for temporal recency.

Eventful Transformers [2] reuse unchanged token computation across video observations and report savings on trained recognition tasks. We use their original EventfulBlock implementation as an external comparison, replacing only selection policies in a controlled random-weight experiment. Our timings are not reproductions of their published dataset results. DINOv2 [3] provides visual features for a historical exploratory vision engine; the cleaner random-weight benchmarks discussed here are separate from that pretrained prototype.

The TempCompass benchmark [4] uses contrasting videos and tests action, direction, speed, temporal order and attribute changes. It is suitable for investigating whether additional temporal evidence improves video reasoning. SmolVLM [5] provides a resource-conscious multimodal model family; we use one frozen video-capable checkpoint in a local smoke test.

Video-of-Thought [6] uses spatiotemporal scene graphs to connect perception to reasoning. CoTracker [7] estimates trajectories of image points, while Motion-as-Prompt [8] (a preprint) presents tracked movement directly on sampled frames. These approaches motivate an explicit future spatial interface rather than verbose patch-count JSON. We do not claim to reproduce or outperform these methods.

## 3. Four-state representation and implementation

### 3.1 Classical timed state

For spatial location i observed at time t, define S_i(t) = (b_i(t), tau_i(t)), with target b_i in {0,1} and nonnegative remaining settling time tau_i in milliseconds. The categorical label is determined by b_i and whether tau_i is zero.

| State | Target b | Timer tau | Interpretation |
| --- | --- | --- | --- |
| 0 | 0 | 0 | Settled toward inactivity |
| 1 | 1 | 0 | Settled toward activity |
| 0- | 0 | >0 | Transition pending toward inactivity |
| 1- | 1 | >0 | Transition pending toward activity |

Between uninterrupted observations, tau_next = max(0, tau - delta_t). When the target changes, a configured settling interval restarts the countdown; a reversing input can reset it again. These are observation-based software timestamps, not measurements of electronic metastability or switching voltage.

The reference logic assigns possible bits P(S) = {b} when tau=0, and {0,1} otherwise. For a Boolean operation f, the eventual target is f(b_a,b_b). If f is constant over the Cartesian product P(S_a) x P(S_b), the result can settle immediately; otherwise the reference uses max(tau_a,tau_b) as its conservative remaining time. For example, AND of a settled zero and a pending one returns settled zero. NOT inverts the target and retains the timer. The model assumes unchanged inputs while advancing the countdown and ignores physical gate delays.

### 3.2 Spatial activity and feature validity

The default gate divides a 518 x 518 RGB or grayscale observation into nonoverlapping 14 x 14 patches, giving N = 37 x 37 = 1,369 spatial positions. For patch i, compute the fraction of pixels whose maximum absolute channel difference from the previous frame exceeds threshold theta. A target turns on if this fraction is at least 0.06 at theta=18 and remains on while it meets the lower threshold theta=9. Default settling duration is 250 ms; maximum reference age is 1,000 ms. These are configurable heuristic parameters, not universal constants.

The state describes observed motion activity, not object identity, object presence or an independently tracked trajectory. The frame-to-frame state is advanced independently of the cached feature reference in the decoupled policies. Let R_i denote pixels at the last scheduled refresh. Threshold decoupling refreshes when reference drift exceeds its threshold or the cache is overdue; exact decoupling refreshes on any pixel difference (or expiry/force). The coupled policy also schedules active target, changed target and pending states. All policies initialize the cache densely. A refresh mask indicates work scheduled by the gate; it is not evidence that a downstream model actually skipped computation.

Under deterministic, patch-local projection with fixed weights, geometry and preprocessing, exact decoupling preserves cached patch features when unrefreshed input patches are equal to their references. This does not imply full-transformer equivalence: unchanged query features can still acquire different context when other keys and values change. The legacy RGB/DINOv2 prototype has distinct pixel-level timing and camera compensation rules [9] and should not be conflated with the generic gate.

### 3.3 Architecture and integration

| Module | Function and scope |
| --- | --- |
| TemporalState | Reference target and transition countdown |
| TemporalGate | Spatial state grid, timer and refresh mask |
| TorchPatchEncoder | Actual selected patch-local projection with feature cache |
| InformationExtractor | Baseline and exact state-change runs |
| LLMAdapter | Provider-neutral JSON; no inference/API calls |
| TensorAdapter (dev) | Aligned features and temporal tensors on device |
| TemporalAttention (dev) | Conservative or approximate cached attention |

The event extractor stores the initial categorical grid and ordered changes as half-open row-major runs [start,end). Given the baseline and every subsequent delta, categorical states are reconstructible at observation times. The representation does not reconstruct source RGB pixels, continuous countdown history, hidden motion or semantic features. Observed state duration, remaining time at change and active refresh runs have distinct meanings. Run-length coding can be larger for fragmented activity.

The development tensor interface retains original features of shape N x D and separately stores uint8 state codes, float64 countdown/cache age and a boolean refresh mask. An optional augmented tensor adds seven channels (four one-hot categories, two timing channels and a mask). A custom model must be configured or trained to consume that larger feature width; an unchanged pretrained network does not automatically interpret these channels.

### 3.4 Attention and dispatch

For A refreshed rows among N positions, selective queries can compute A*N query-key pairs per head instead of N*N in a non-refresh observation, using full cached context. At N=1,369 and A=100 this would be 136,900 rather than 1,874,161 pairs (92.70% fewer logical pairs). Cached inactive outputs may become stale. Conservative attention refreshes every query on an input change and reuses unmodified K/V projections; dense parity is conditional on the supplied feature rows and cache validity. Periodic refresh controls age, not a numerical error bound.

The prototype includes native tensor gates, packed projections, adaptive dispatch, time-controlled switching and contextual softmax-statistics repair. Each can reduce some logical work while increasing cache memory, copies, masking, kernel launches or synchronization. Consequently, count savings, latency, numerical error, peak memory, and task accuracy must be measured separately. Device-resident PyTorch execution is not synonymous with a fused GPU kernel.

## 4. Evaluation design and evidence provenance

We distinguish three experimental questions. E1 asks whether state and refresh behavior is recoverable in deterministic tests. E2 asks whether the temporal policy improves the speed/error trade-off over dense execution and matched binary caching. E3 asks whether the same visual input plus temporal evidence improves reasoning accuracy relative to binary representations. These are different hypotheses: neither refresh eligibility nor dense-output similarity establishes real task accuracy.

The package release was verified on PyPI; development source and experiment scripts were inspected on GitHub. Numerical observations below are either already documented in the repository or transcribed from author-supplied terminal outputs. We did not independently rerun the original GPU, model-download or video workloads for this draft. The electronic supplement records the reported values and their limitations, rather than presenting them as original raw machine-generated result files. The unsupplied per-frame JSON, run commands, input hashes, seeds and complete environment prevent exact historical reproduction for some runs.

### 4.1 Synthetic verification

The author reported a zero frame followed by an identical frame: 0 active, 1,369 reusable patches (100% eligibility for that comparison before expiry). Changing a 140 x 140 pixel block aligned to the grid scheduled 100 active patches, leaving 1,269 eligible for reuse (92.70%). The extracted stream included the baseline and a 0 to 1- transition with 250 ms remaining. These examples verify expected accounting; they do not measure end-to-end inference speed.

The repository also documents a deterministic 20-observation, four-patch feature-cache benchmark [9]. Its reported results follow. Error is compared with dense patch-local features; total possible computed rows are 80.

| Policy | Rows / 80 | Reuse | Feature RMSE |
| --- | --- | --- | --- |
| Dense | 80 | 0% | 0 |
| Binary threshold | 10 | 87.5% | 0.01484 |
| Coupled | 25 | 68.75% | 0.00036 |
| Decoupled threshold | 10 | 87.5% | 0.01484 |
| Decoupled exact | 11 | 86.25% | 0 |

The equal threshold-based refresh counts and error show that four-state tracking did not inherently save more computation than a matched binary reference cache. Exact decoupling reduced work relative to coupled gating while preserving exact patch-local outputs on this toy example; it is not evidence of superiority over a matched binary exact policy.

### 4.2 Attention-only CPU workload

The author ran the initial attention benchmark on CPU with PyTorch 2.11.0+cu128, one thread, fixed random weights and controlled feature changes. Representative single reported run values are shown; the code uses repeated timings and compares logical query-key pairs and output RMSE with dense attention. No recognition task or trained weights were used.

| N | Scenario | Dense ms | Conservative ms | Selective ms | Selective RMSE |
| --- | --- | --- | --- | --- | --- |
| 64 | Static | 0.2227 | 0.1851 | 0.1738 | 1.53e-8 |
| 64 | Sparse | 0.2174 | 0.3958 | 0.3573 | 0.0173 |
| 256 | Static | 0.9681 | 0.2522 | 0.2546 | 1.22e-8 |
| 256 | Sparse | 1.0709 | 0.9500 | 0.5473 | 0.00974 |
| 256 | All changed | 0.8771 | 0.9488 | 0.9038 | 9.21e-8 |

The static N=256 conservative policy achieved a reported 3.84x attention-call speed ratio, and the sparse selective policy 1.96x. The 64-token changing case illustrates overhead: both were slower than dense. Conservative dense parity and selective active-row parity were reported true for this run. The result characterizes an attention-reuse mechanism with supplied masks, not a four-state-over-binary advantage.

### 4.3 Local real-video random-weight pipeline

The local CUDA benchmark processed 300 real video frames with 1,369 patches, random nonoverlapping patch projection and one attention layer. The same model weights and observations are used across modes. Reported RTX 2050 machine context, with PyTorch 2.11.0+cu128 and CUDA 12.8; the exact source video and its SHA-256 were not supplied. Timing covers the patch-to-attention pipeline, not decode or semantic recognition. Table values are one author-reported run; logical savings are not measured FLOPs or physical energy.

| Mode | Mean ms | Speed ratio | Patch reuse | Pair saved | Output RMSE |
| --- | --- | --- | --- | --- | --- |
| Dense | 4.750 | 1.00x | 0% | 0% | 0 |
| Binary threshold (native) | 4.304 | 1.10x | 94.13% | 46.33% | 0.000183911 |
| Four-state decoupled | 5.264 | 0.90x | 94.13% | 46.33% | 0.000183911 |
| Binary packed threshold | 4.000 | 1.19x | 94.13% | 46.33% | 0.000183911 |
| Four-state packed decoupled | 5.072 | 0.94x | 94.13% | 46.33% | 0.000183911 |
| Four-state selective | 4.501 | 1.06x | 94.13% | 82.57% | 0.000853953 |
| Binary packed selective | 3.222 | 1.47x | 94.13% | 82.57% | 0.000853953 |
| Four-state packed selective | 4.231 | 1.12x | 94.13% | 82.57% | 0.000853953 |

The packed selective four-state mode was approximately 31% slower than its matched packed binary counterpart (4.231/3.222 - 1), despite the same reported reuse and RMSE. This is contrary to an inherent efficiency advantage of recording all four states. Selective approaches saved more logical pairs while increasing output error relative to conservative threshold modes. A separate compiled-gate attempt failed because Triton was missing in the Windows installation; no compiled performance result is claimed.

Other author-reported experiments tested timed dispatch, contextual repair and native exact caching. The timed controller reduced dense-boundary switches from 25 (instantaneous adaptive exact) to 7 (timed exact) in one run, but timed exact still took 6.585 ms versus 4.667 ms dense. Contextual repair closely matched its conservative comparator in one reported run (RMSE 2.8162448e-7) but was slower. These are diagnostic results, with values retained in the supplement; they are not evidence of general efficiency or accuracy.

### 4.4 Original Eventful Transformer comparison

The code pins upstream Eventful Transformer [2] to commit 141981daeb332025f58e54bc527c694725ea1479. Fixed nonzero random weights are shared between dense, binary and four-state selection policies. The equal-threshold modes isolate overhead; shared-state variants reuse a controller instead of independently re-estimating state at each gate. Earlier zero-initialized results are excluded because they were degenerate. The later author-reported run includes the shared controller.

| Mode | Mean ms | QKV saved | Projection saved | MLP saved | Output RMSE |
| --- | --- | --- | --- | --- | --- |
| Dense | 4.320 | 0% | 0% | 0% | 0 |
| Binary | 10.686 | 89.13% | 93.40% | 89.74% | 0.00595887 |
| Four equal | 18.394 | 89.13% | 93.40% | 89.74% | 0.00595887 |
| Four adaptive | 17.867 | 88.66% | 94.15% | 90.20% | 0.00736875 |
| Shared equal | 12.130 | 89.13% | 93.40% | 89.74% | 0.00595887 |
| Shared adaptive | 12.169 | 88.55% | 92.93% | 90.14% | 0.00704136 |

Matching uniform thresholds yields matching row counts/error but higher four-state latency. Shared control reduces this overhead relative to separate four-state gates, yet remains slower than the binary policy in the reported run. The original Eventful Transformer paper evaluated trained networks; this experiment intentionally does not. Establishing a new performance frontier requires comparisons across thresholds at comparable quality, not a single heuristic or speed claim.

### 4.5 TempCompass video-reasoning smoke test

The local dataset comprised 410 extracted videos and 1,580 multiple-choice questions (author inventory). The reproducible pilot sampler is designed for 20 distinct clips and 25 questions, with five questions per category; that full pilot has not yet been reported. The completed smoke selected one direction question and one clip using seed 20261222. Extraction used 150 frames on CUDA, nominal timestamps, eight visual references, and a 4 x 4 region summary over eight time bins. Reported extraction processed 21.2 FPS (excluding some overhead), required 8.113 s total, and emitted 808,969 bytes of full temporal JSON. The latter is an audit record, not the model prompt or compression relative to pixels.

The corrected inference used frozen SmolVLM2-500M-Video-Instruct [5,10], cached revision 4cde9d208e19519c36917aa170fffc7e381aa0ad, CPU float32, deterministic generation of up to 16 tokens, and no paid API calls. A CUDA attempt failed due to 4 GiB VRAM capacity; an earlier image-tiling configuration exceeded the 8,192-token context. We exclude the failed/over-context run from the completed comparison. Corrected B-E use the same eight chronological images without image splitting; A uses the original video decoded into up to eight sampled frames with its native video processor. A is not perfectly matched to B-E in preprocessing. D and E encode the same joint target/pending categories, temporal counts and durations, with different labels.

| Method | Input tokens | Latency (s) | Valid choice? | Correct |
| --- | --- | --- | --- | --- |
| A: Native video | 721 | 13.1891 | Yes | 0/1 |
| B: Reference frames | 757 | 11.4493 | Yes | 0/1 |
| C: Frames + binary | 2,356 | 18.0374 | No | 0/1 |
| D: Frames + binary timing | 4,262 | 32.3116 | No | 0/1 |
| E: Frames + four-state timing | 4,252 | 39.1945 | No | 0/1 |

B-E use identical visual attachments and the same model; the metadata prompts add context, not an automatic tensor integration. Input token counts include processor-expanded visual placeholders. Latency includes preprocessing and generation, excludes model loading and separate temporal extraction, and was measured once per variant in a fixed order. The evaluator counted nonblank invalid answers as incorrect. All five methods failed this single question, with three metadata variants returning descriptive text instead of an option. E required about 5.62x the input tokens of B and only ten fewer than information-equivalent D. No reasoning improvement, token savings over visual frames alone, or statistically meaningful accuracy difference is demonstrated.

A separate raw-next-token choice-scoring mode was added after the smoke failure. It chooses the maximum among consistently tokenized option labels without accessing the scoring key; this can distinguish format failures from option-ranking outcomes, but is sensitive to label priors and is a different protocol. Its real-model results have not been reported and must not be merged with the free-generation scores.

## 5. Discussion and future evaluation

The current evidence supports a classical, inspectable temporal representation and functional software components. It does not support a general speedup relative to equivalent binary logic. Logical work reduction can be swamped by dispatch and memory overhead, especially with small sequences or dense GPU kernels. Equal-information binary controls are essential because target-plus-pending labels are a reversible categorical encoding of two bits, and timers are additional shared information.

The reasoning experiment suggests a distinct failure mode: temporal patch counts do not establish which object moved, its direction, motion relative to the camera, or depth. Verbose numeric JSON may also be difficult for small pretrained VLMs to interpret. We propose a future spatial-temporal extractor using motion-history maps [1], sparse feature trajectories [7], and visual prompting [8]. A CPU OpenCV implementation could estimate image-plane movement, estimate dominant background motion when supported, and overlay sparse tracks or transition colours on fixed-budget visual frames. This is a proposed experiment, not an implemented or measured result in this manuscript.

The next evaluation should lock sampling and scoring before viewing answers; test complete matched cases, including original/reversed conflicting clips; compare plain frames, conventional motion-history/flow visual prompts, binary-plus-time overlays, and four-state overlays with matched visual budgets and identical movement evidence. Compare answer validity, accuracy by category, paired differences with confidence intervals, input tokens, extraction/processing latency and peak memory. A larger model and repeatable runs on a second machine would test generality. Relative image-plane velocity is not physical speed without calibration and depth; camera motion and occlusion can invalidate tracking assumptions. Do not optimize thresholds on the reported test answers.

## 6. Limitations and conclusion

This draft records an exploratory development program rather than a peer-reviewed or independently replicated benchmark suite. Most historical performance outputs are author-supplied summaries, with exact historical source revisions and per-frame data missing. The clean synthetic script and regression tests are runnable; the real-video and LLM runs require local video data, compatible dependencies, and hardware. Some earlier tests involved random weights, so output RMSE cannot establish recognition quality. The single TempCompass question cannot estimate population accuracy. Storage and energy claims are not established: the full state representation includes timers; caches and metadata consume memory; no energy or material switching measurement was made.

Stateof4 provides a publicly released software representation and research tools for making timing explicit in spatial computation. The observed trade-offs and negative results motivate separating activity from cache validity, improving hardware execution and transforming temporal evidence into motion-aware spatial inputs. Whether four-state timing improves decisions over an equally informed binary system remains the central open hypothesis.

## Code, data and release availability

The MIT-licensed [repository](https://github.com/Calsie-ai/Stateof4) contains implementation, tests, benchmark scripts, integration documentation and a citation file. The [published v0.4.0 distribution](https://pypi.org/project/stateof4/0.4.0/) was uploaded on 20 December 2026 with verified PyPI provenance; the publishing commit is [4bb493e498e50c5bf6287e7e43a70c75fae702cb](https://github.com/Calsie-ai/Stateof4/tree/4bb493e498e50c5bf6287e7e43a70c75fae702cb). The development benchmark source is pinned at [4c9637d425603964572b5579d125eb9aebd36555](https://github.com/Calsie-ai/Stateof4/tree/4c9637d425603964572b5579d125eb9aebd36555), with version 0.5.0.dev0; TempCompass experiment code is pinned at [214b9fa99a99c566fb221a2c17640d3451a341bb](https://github.com/Calsie-ai/Stateof4/tree/214b9fa99a99c566fb221a2c17640d3451a341bb). The completed free-generation smoke preceded the choice-scoring addition (commit da5030ff48efd0117e81a58d637853f0539553be). Source snapshots enable inspection and new reproduction; they alone do not authenticate historical timing reports.

The paper branch includes a reproducibility guide and transcribed benchmark observations. Dataset files and model weights are not redistributed. TempCompass is separately available from [lmms-lab/TempCompass](https://huggingface.co/datasets/lmms-lab/TempCompass); the model checkpoint and external resources retain their respective licenses. The manuscript is an author-review draft; no institutional affiliation, funding claim or independent certification is asserted.

## References

[1] A. F. Bobick and J. W. Davis. The Recognition of Human Movement Using Temporal Templates. IEEE Transactions on Pattern Analysis and Machine Intelligence, 23(3), 257-267, 2001. [doi:10.1109/34.910878](https://doi.org/10.1109/34.910878).

[2] M. Dutson, Y. Li, and M. Gupta. Eventful Transformers: Leveraging Temporal Redundancy in Vision Transformers. ICCV, 2023. [arXiv:2308.13494](https://arxiv.org/abs/2308.13494).

[3] M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. 2023. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193).

[4] Y. Liu et al. TempCompass: Do Video LLMs Really Understand Videos? Findings of ACL, 8731-8772, 2024. [doi:10.18653/v1/2024.findings-acl.517](https://aclanthology.org/2024.findings-acl.517/).

[5] A. Marafioti et al. SmolVLM: Redefining small and efficient multimodal models. 2025. [arXiv:2504.05299](https://arxiv.org/abs/2504.05299).

[6] H. Fei et al. Video-of-Thought: Step-by-Step Video Reasoning from Perception to Cognition. ICML, PMLR 235, 13109-13125, 2024. [PMLR](https://proceedings.mlr.press/v235/fei24a.html).

[7] N. Karaev et al. CoTracker: It is Better to Track Together. ECCV, 2024. [arXiv:2307.07635](https://arxiv.org/abs/2307.07635).

[8] X. Sun et al. Motion-as-Prompt: Enhancing Motion Reasoning in Multimodal Large Language Models via Motion-Guided Cross-Frame Visual Prompting. 2026, preprint. [arXiv:2608.11655](https://arxiv.org/abs/2608.11655).

[9] S. Giri. Stateof4: Spatiotemporal Logic. Research software and development documentation. [GitHub](https://github.com/Calsie-ai/Stateof4) and [PyPI v0.4.0](https://pypi.org/project/stateof4/0.4.0/), 2026.

[10] Hugging Face Smol Models Research. SmolVLM2-500M-Video-Instruct. [Checkpoint and model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct).
