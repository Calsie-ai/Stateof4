"""Run independent, local SmolVLM2 trials from the answer-free upload manifest."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import time

from prepare import MODES, read_json, write_json

DEFAULT_MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
FIELDS = ["case_id", "mode", "answer", "latency_ms", "input_tokens"]


def trial_messages(entry):
    """Use original video for A; all other modes receive the exact image list."""
    if entry["mode"] not in MODES:
        raise ValueError("unknown trial mode")
    attachments = entry["attachments"]
    if entry["mode"] == "A_video":
        if len(attachments) != 1 or Path(attachments[0]).suffix.lower() != ".mp4":
            raise ValueError("A_video must have exactly one MP4 attachment")
        media = [{"type": "video", "path": attachments[0]}]
    else:
        if not attachments or any(Path(p).suffix.lower() not in (".jpg", ".jpeg", ".png")
                                  for p in attachments):
            raise ValueError("frame trials must have only image attachments")
        media = [{"type": "image", "path": p} for p in attachments]
    for p in [entry["prompt"], *attachments]:
        if not Path(p).is_file():
            raise FileNotFoundError(p)
    return [{"role": "user", "content": media + [
        {"type": "text", "text": Path(entry["prompt"]).read_text(encoding="utf-8")}
    ]}]


def decode_video_cv2(path, max_frames, target_fps=4):
    """Decode a bounded uniform sample of the original MP4, with source timestamps."""
    import math
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open original video: {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if total < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid source frame count/FPS: {path}")
        duration = total / fps
        count = min(max_frames, total, max(1, round(duration * target_fps)))
        indices = np.linspace(0, total - 1, count, dtype=int)
        frames = []
        current = -1
        for index in indices:
            while current < index:
                if not cap.grab():
                    raise ValueError(f"Video ended before requested frame {index}: {path}")
                current += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {index}: {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        metadata = dict(total_num_frames=total, fps=fps, duration=duration,
                        frames_indices=indices.tolist())
        return np.stack(frames), metadata
    finally:
        cap.release()


def load_plan(base):
    entries = read_json(base / "uploads_local.json")
    keys = [(e["case_id"], e["mode"]) for e in entries]
    if not entries or len(set(keys)) != len(keys):
        raise ValueError("empty or duplicate trials")
    groups = {}
    for e in entries:
        trial_messages(e)
        groups.setdefault(e["case_id"], {})[e["mode"]] = e
    for case, group in groups.items():
        if set(group) != set(MODES):
            raise ValueError(f"incomplete trial group: {case}")
        if any(group[m]["attachments"] != group["B_frames"]["attachments"] for m in MODES[2:]):
            raise ValueError(f"unmatched image attachments: {case}")
    return entries


def save_predictions(path, entries, completed):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for e in entries:
            key = (e["case_id"], e["mode"])
            writer.writerow(dict(case_id=key[0], mode=key[1],
                                 **completed.get(key, {})))
    os.replace(tmp, path)


def option_labels(prompt):
    """Extract the official option letters, excluding metadata and frame lists."""
    question = prompt.split("\n\nAttached visual frames, in chronological order:", 1)[0]
    labels = re.findall(r"(?m)^[ \t]*([A-Z])[.)][ \t]+\S", question)
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("Cannot identify unique multiple-choice answer options")
    return labels


def option_token_ids(tokenizer, labels):
    """Use one consistent single-token spelling across all choices."""
    for prefix in (" ", ""):
        encoded = [tokenizer.encode(prefix + label, add_special_tokens=False)
                   for label in labels]
        if all(len(ids) == 1 for ids in encoded):
            ids = [row[0] for row in encoded]
            if len(set(ids)) == len(labels) and all(
                    tokenizer.decode([token]).strip() == label
                    for label, token in zip(labels, ids)):
                return prefix, dict(zip(labels, ids))
    raise ValueError("No consistent single-token option spelling for this tokenizer")


def validate_context(input_tokens, max_new_tokens, limit):
    """Never truncate questions or temporal evidence silently."""
    if input_tokens + max_new_tokens > limit:
        raise ValueError(
            f"Trial would exceed context: {input_tokens} input + "
            f"{max_new_tokens} output > {limit}. "
            "Use a smaller matched evidence budget and a new run name."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("benchmarks/TempCompass/pilot"))
    p.add_argument("--evidence-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default="main")
    p.add_argument("--run-name", default="hf_smolvlm2_500m_matched")
    p.add_argument("--max-trials", type=int, default=5, help="maximum NEW trials this invocation")
    p.add_argument("--video-frames", type=int, default=8, help="cap video baseline sampling")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--answer-mode", choices=("free", "choice"), default="free",
                   help="choice ranks valid option letters using raw next-token logits")
    p.add_argument("--dry-run", action="store_true", help="validate local inputs; no model imports")
    args = p.parse_args()
    if (not args.run_name.isidentifier() or args.max_trials < 1 or
            not 1 <= args.video_frames <= 32 or args.max_new_tokens < 1):
        p.error("invalid run name, trial limit, frame cap or output-token limit")
    base = args.out / f"prompts_{args.evidence_device}"
    entries = load_plan(base)
    print(f"{len(entries)} trials validated; up to {args.max_trials} new trials")
    if args.dry_run:
        for e in entries[:args.max_trials]:
            print(e["case_id"], e["mode"], len(e["attachments"]), "attachments")
        print("Dry run only: no model loading, downloads or inference.")
        return

    # Explicitly require cached model artifacts. Download separately using hf download.
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; choose --device cpu explicitly")
    device = torch.device(args.device)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
             ) if device.type == "cuda" else torch.float32
    # Match the Transformers-only download: ONNX exports are not required.
    snapshot = Path(snapshot_download(args.model, revision=args.revision,
                                      local_files_only=True, ignore_patterns=["onnx/*"]))
    run = base / args.run_name
    generation_budget = 1 if args.answer_mode == "choice" else args.max_new_tokens
    fingerprint = hashlib.sha256()
    fingerprint.update((base / "uploads_local.json").read_bytes())
    for e in entries:
        fingerprint.update(Path(e["prompt"]).read_bytes())
    config = dict(model=args.model, requested_revision=args.revision,
                  resolved_revision=snapshot.name, transformers=transformers.__version__,
                  torch=str(torch.__version__), device=args.device,
                  device_name=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                  dtype=str(dtype), video_frames_cap=args.video_frames,
                  video_sampling_fps=4, video_decoder="opencv",
                  image_splitting=False, context_guard=True,
                  max_new_tokens=generation_budget,
                  do_sample=False, plan_sha256=fingerprint.hexdigest())
    if args.answer_mode == "choice":
        config.update(answer_mode="choice", choice_scoring="raw_next_token_logits_v1")
    if (run / "config.json").exists():
        if read_json(run / "config.json") != config:
            raise SystemExit("Run configuration changed; use a new --run-name")
    else:
        if run.exists():
            raise SystemExit("Run folder already exists without config; choose a new --run-name")
        run.mkdir(parents=True)
        write_json(run / "config.json", config)

    # Each completed inference is journaled; predictions are regenerated from that journal.
    completed = {}
    journal = run / "trials.jsonl"
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["case_id"], row["mode"])
            if key in completed:
                raise ValueError("duplicate completed trial")
            completed[key] = {k: row[k] for k in FIELDS[2:]}
    pending = [e for e in entries if (e["case_id"], e["mode"]) not in completed]
    save_predictions(run / "predictions.csv", entries, completed)
    if not pending:
        print("All trials already completed.")
        return

    print(f"Loading cached {args.model} ({dtype}) on {device}...", flush=True)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                                              trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        dtype=dtype, use_safetensors=True).to(device).eval()
    text_config = getattr(model.config, "text_config", model.config)
    limits = [getattr(processor.tokenizer, "model_max_length", None),
              getattr(text_config, "max_position_embeddings", None)]
    context_limit = min((v for v in limits if isinstance(v, int) and 0 < v < 10**9),
                        default=8192)
    print(f"Context limit: {context_limit}; image splitting disabled for B-E.", flush=True)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
    for e in pending[:args.max_trials]:
        messages = trial_messages(e)
        sync()
        start = time.perf_counter()
        opts = {"images_kwargs": {"do_image_splitting": False}}
        video_meta = None
        if e["mode"] == "A_video":
            # Pass already-decoded RGB frames to the video processor, not a path.
            # This bypasses TorchCodec without changing B-E image inputs.
            frames, video_meta = decode_video_cv2(e["attachments"][0], args.video_frames)
            messages[0]["content"][0] = {"type": "video", "video": frames}
            opts = {"do_sample_frames": False, "video_metadata": [video_meta]}
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", processor_kwargs=opts)
        n = int(inputs["input_ids"].shape[-1])
        validate_context(n, generation_budget, context_limit)
        print(f"Prepared {e['case_id']} {e['mode']}: {n} input tokens", flush=True)
        # Keep token IDs/masks integral; cast floating visual inputs only.
        inputs = {k: v.to(device=device, dtype=dtype) if v.is_floating_point()
                  else v.to(device) for k, v in inputs.items() if torch.is_tensor(v)}
        sync()
        processed = time.perf_counter()
        choice_metrics = {}
        if args.answer_mode == "choice":
            labels = option_labels(messages[0]["content"][-1]["text"])
            prefix, choice_ids = option_token_ids(processor.tokenizer, labels)
            with torch.inference_mode():
                result = model.generate(**inputs, do_sample=False, max_new_tokens=1,
                                        return_dict_in_generate=True, output_logits=True)
            ids = result.sequences
            logits = result.logits[0][0].float()
            selected = logits[list(choice_ids.values())]
            if not bool(torch.isfinite(selected).all()):
                raise ValueError("Nonfinite option logits")
            probs = torch.softmax(selected, dim=0).cpu().tolist()
            answer = labels[int(selected.argmax().item())]
            choice_metrics = dict(choice_token_ids=choice_ids, choice_prefix=prefix,
                                  relative_option_probabilities=dict(zip(labels, probs)),
                                  unrestricted_next_token=processor.batch_decode(
                                      ids[:, n:], skip_special_tokens=True)[0])
            del result, logits, selected
        else:
            with torch.inference_mode():
                ids = model.generate(**inputs, do_sample=False, max_new_tokens=generation_budget)
            raw = processor.batch_decode(ids[:, n:], skip_special_tokens=True)[0].strip()
            # Preserve invalid responses as incorrect, not missing. Never access answer key.
            answer = raw or "[empty model output]"
        sync()
        generated = time.perf_counter()
        row = dict(case_id=e["case_id"], mode=e["mode"], answer=answer,
                   latency_ms=round((generated-start)*1000, 3), input_tokens=n,
                   preprocess_ms=round((processed-start)*1000, 3),
                   generate_ms=round((generated-processed)*1000, 3),
                   generated_tokens=int(ids.shape[-1]-n), video_metadata=video_meta,
                   **choice_metrics)
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        completed[(e["case_id"], e["mode"])] = {k: row[k] for k in FIELDS[2:]}
        save_predictions(run / "predictions.csv", entries, completed)
        print(f"{e['case_id']} {e['mode']:15} {answer!r} | {n} input tokens | "
              f"{row['latency_ms']:.1f} ms", flush=True)
        del inputs, ids
    print(f"Completed {len(completed)}/{len(entries)}; predictions: {run / 'predictions.csv'}")


if __name__ == "__main__":
    main()
