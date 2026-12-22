"""Score saved model answers against the separate official answer key."""
import argparse
import csv
import math
from pathlib import Path

from prepare import MODES, answer_letter, read_json, write_json


def score(cases, keys, predictions):
    expected={(c["case_id"],mode) for c in cases for mode in MODES}
    got={}
    for row in predictions:
        pair=(row["case_id"],row["mode"])
        if pair not in expected or pair in got:
            raise ValueError(f"unknown or duplicate prediction {pair}")
        raw=row["answer"].strip()
        if raw:
            got[pair]=answer_letter(raw)  # invalid nonblank response is incorrect
        else:
            got[pair]=None
    # Blank predictions are missing; invalid nonblank responses are evaluated.
    attempted={(r["case_id"],r["mode"]) for r in predictions if r["answer"].strip()}
    def summarize(subset, mode):
        rows=[(c["case_id"],mode) for c in subset]
        done=[r for r in rows if r in attempted]
        correct=sum(got[r]==keys[r[0]] for r in done)
        return dict(expected=len(rows),answered=len(done),correct=correct,
                    accuracy_answered=correct/len(done) if done else None,
                    accuracy_all=correct/len(rows) if rows else None)
    dims=sorted({c["dim"] for c in cases})
    result={}
    for mode in MODES:
        result[mode]={"overall":summarize(cases,mode),
            "by_category":{d:summarize([c for c in cases if c["dim"]==d],mode) for d in dims}}
    paired=[c for c in cases if all((c["case_id"],m) in attempted for m in MODES)]
    return dict(modes=result,paired_all_modes_count=len(paired),
                paired={m:summarize(paired,m) for m in MODES})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("benchmarks/TempCompass/pilot"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--predictions", type=Path, help="optional alternate predictions.csv")
    args=p.parse_args()
    cases=read_json(args.out/"manifest.json")["cases"]
    keys=read_json(args.out/"answer_key.json")
    if set(keys)!={c["case_id"] for c in cases}:
        raise ValueError("answer key does not match manifest")
    base=args.out/f"prompts_{args.device}"
    predictions_path=args.predictions or base/"predictions.csv"
    with predictions_path.open(newline="",encoding="utf-8-sig") as handle:
        predictions=list(csv.DictReader(handle))
    report=score(cases,keys,predictions)
    for mode,stats in report["modes"].items():
        s=stats["overall"]
        print(f"{mode:15} {s['correct']}/{s['answered']} answered correct; coverage {s['answered']}/{s['expected']}")
    print("Cases completed across all modes:",report["paired_all_modes_count"])
    # Optional manually captured inference metrics, never infer them from text size.
    for mode in MODES:
        metrics={}
        for name in ("latency_ms","input_tokens"):
            values=[]
            for r in predictions:
                if r["mode"]==mode and r.get("answer","").strip() and r.get(name,"").strip():
                    value=float(r[name])
                    if not math.isfinite(value) or value<0:
                        raise ValueError(f"invalid {name}")
                    values.append(value)
            metrics[name]=dict(count=len(values),mean=sum(values)/len(values) if values else None)
        report["modes"][mode]["inference_metrics"]=metrics
    write_json(predictions_path.with_name("scores.json"),report)


if __name__=="__main__":
    main()
