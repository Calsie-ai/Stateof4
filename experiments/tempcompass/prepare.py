"""Select a seeded, balanced local TempCompass pilot; keep answers separate."""
import argparse
import json
import random
import re
from pathlib import Path

CATEGORIES = ("action", "direction", "speed", "order", "attribute_change")
MODES = ("A_video", "B_frames", "C_binary", "D_binary_time", "E_stateof4")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def answer_letter(text):
    match = re.fullmatch(r"\s*([A-Z])(?:[.)]\s*[^\n]*)?\s*", str(text), re.I)
    return match.group(1).upper() if match else None


def select_rows(rows, categories, videos_per_category, questions_per_category, seed):
    """Disjoint video selection across categories, then extra question variants."""
    if not 1 <= videos_per_category <= questions_per_category:
        raise ValueError("require 1 <= videos per category <= questions per category")
    rng = random.Random(seed)
    chosen, used = [], set()
    for category in categories:
        group = [r for r in rows if r["dim"] == category]
        by_video = {}
        for row in group:
            by_video.setdefault(row["video_id"], []).append(row)
        candidates = sorted(set(by_video) - used)
        rng.shuffle(candidates)
        ids = candidates[:videos_per_category]
        if len(ids) != videos_per_category:
            raise ValueError(f"not enough disjoint videos for {category}")
        used.update(ids)
        remaining = []
        for vid in ids:
            questions = sorted(by_video[vid], key=lambda r: r["row_id"])
            rng.shuffle(questions)
            chosen.append(questions[0])
            remaining.extend(questions[1:])
        rng.shuffle(remaining)
        extra = questions_per_category - videos_per_category
        if len(remaining) < extra:
            raise ValueError(f"not enough additional questions for {category}")
        chosen.extend(remaining[:extra])
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/TempCompass"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/TempCompass/pilot"))
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--videos-per-category", type=int, default=4)
    parser.add_argument("--questions-per-category", type=int, default=5)
    args = parser.parse_args()
    if len(set(args.categories)) != len(args.categories):
        parser.error("duplicate categories")
    import pandas as pd
    parquet = args.dataset / "multi-choice/test-00000-of-00001.parquet"
    df = pd.read_parquet(parquet)
    required = {"video_id", "question", "answer", "dim"}
    if not required <= set(df.columns):
        raise ValueError(f"missing dataset columns: {required-set(df.columns)}")
    videos = {}
    for file in sorted((args.dataset / "videos").rglob("*.mp4")):
        if file.stem in videos:
            raise ValueError(f"duplicate video stem {file.stem}")
        videos[file.stem] = file
    rows = []
    for i, row in enumerate(df.to_dict("records")):
        vid = str(row["video_id"])
        if vid not in videos:
            raise ValueError(f"video not found for {vid}")
        letter = answer_letter(row["answer"])
        if letter is None or not re.search(rf"(?m)^\s*{letter}[.)]\s", row["question"]):
            raise ValueError(f"invalid answer label at row {i}")
        rows.append(dict(row_id=i, video_id=vid, question=row["question"],
                         answer=letter, dim=row["dim"]))
    chosen = select_rows(rows, args.categories, args.videos_per_category,
                         args.questions_per_category, args.seed)
    # Case IDs do not encode the label or video ID. Only local manifest maps IDs.
    by_id = {}
    cases, answers = [], {}
    for n, row in enumerate(chosen, 1):
        vid = row["video_id"]
        alias = by_id.setdefault(vid, f"clip_{len(by_id)+1:03}")
        case = f"q{n:03}"
        cases.append(dict(case_id=case, clip_id=alias, question=row["question"],
                          dim=row["dim"], row_id=row["row_id"]))
        answers[case] = row["answer"]
    clips = {alias: str(videos[vid].resolve()) for vid, alias in by_id.items()}
    if any((args.out / name).exists() for name in ("manifest.json", "answer_key.json")):
        raise SystemExit("Output already contains a manifest; choose a fresh --out directory")
    write_json(args.out / "manifest.json", dict(seed=args.seed, cases=cases, clips=clips,
        source=str(parquet.resolve()), categories=args.categories, modes=MODES))
    write_json(args.out / "answer_key.json", answers)
    print(f"Selected {len(cases)} questions, {len(clips)} unique videos; seed={args.seed}")
    print(f"Saved private scoring key and local manifest under {args.out}")


if __name__ == "__main__":
    main()
