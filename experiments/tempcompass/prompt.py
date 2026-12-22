"""Build answer-free prompts and local attachment manifests; never call a model."""
import argparse
import csv
import json
from pathlib import Path

from prepare import MODES, read_json, write_json

STATE_LEGEND = ["0: settled inactivity","1: settled activity",
                "0-: pending inactivity","1-: pending activity"]
BINARY_TIMING_LEGEND = [[0,0],[1,0],[0,1],[1,1]]


def evidence_variant(summary, mode):
    """C collapses target states. D and E retain exactly the same joint counts."""
    common = dict(regions=summary["regions"],patch_grid=summary["patch_grid"],
        spatial_order="row-major regions, top-left to bottom-right; counts are patch-frame observations",
        time_basis="nominal milliseconds from frame index and reported FPS")
    if mode == "C_binary":
        common["categories"] = ["0: inactive target","1: active target"]
        bins=[]
        for b in summary["bins"]:
            # Index mapping 0,1,2,3 -> 0,1,0,1. Count only target changes.
            transitions=[[0,0],[0,0]]
            for i in range(4):
                for j in range(4):
                    if i%2 != j%2:
                        transitions[i%2][j%2]+=b["transitions"][i][j]
            bins.append(dict(frames=b["frames"],start_ms=b["start_ms"],end_ms=b["end_ms"],
                counts=[[v[0]+v[2],v[1]+v[3]] for v in b["counts"]],transitions=transitions))
        common["bins"]=bins
    elif mode in ("D_binary_time","E_stateof4"):
        common["categories"] = (BINARY_TIMING_LEGEND if mode=="D_binary_time" else STATE_LEGEND)
        common["category_definition"] = ("[target,pending], both binary: target 0 inactive, "
                                         "1 active; pending 1 means transition settling"
                                         if mode=="D_binary_time" else
                                         "four categorical target/settling states")
        common["timing_definition"]="state_age_sum_ms and countdown_sum_ms are sums over patch-frame observations by category"
        common["bins"]=summary["bins"]
    else:
        raise ValueError(f"not a metadata mode: {mode}")
    common["limitations"]="region activity, not object identity, location, direction, or physical speed; camera motion may contribute"
    return common


def make_prompt(question, references=None, evidence=None):
    lines=["Answer the video multiple-choice question using only the supplied evidence.",
           "Return exactly one option letter (for example A). Do not invent unsupported measurements.",
           "",question]
    if references is not None:
        lines.extend(["","Attached visual frames, in chronological order:",
             json.dumps([dict(frame=f["frame"],timestamp_ms=f["timestamp_ms"]) for f in references],
                        separators=(",",":"))])
    if evidence is not None:
        lines.extend(["","Temporal evidence (coarse patch activity, not tracked objects):",
                      json.dumps(evidence,separators=(",",":"),ensure_ascii=False,allow_nan=False)])
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("benchmarks/TempCompass/pilot"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args()
    manifest=read_json(args.out/"manifest.json")
    target=args.out/f"prompts_{args.device}"
    if target.exists():
        raise SystemExit(f"{target} already exists; choose a fresh run")
    target.mkdir(parents=True)
    uploads=[]
    for case in manifest["cases"]:
        cid, clip=case["case_id"],case["clip_id"]
        source=args.out/f"evidence_{args.device}"/clip
        summary=read_json(source/"summary.json")
        report=read_json(source/"report.json")
        refs=report["references"]
        images=[str((source/f["file"]).resolve()) for f in refs]
        for mode in MODES:
            prompt=make_prompt(case["question"],None if mode=="A_video" else refs,
                evidence_variant(summary,mode) if mode in MODES[2:] else None)
            dest=target/cid/(mode+".txt")
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(prompt,encoding="utf-8")
            uploads.append(dict(case_id=cid,mode=mode,prompt=str(dest.resolve()),
                attachments=[manifest["clips"][clip]] if mode=="A_video" else images,
                prompt_utf8_bytes=len(prompt.encode("utf-8"))))
    write_json(target/"uploads_local.json",uploads)
    with (target/"predictions.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=["case_id","mode","answer","latency_ms","input_tokens"])
        writer.writeheader()
        writer.writerows(dict(case_id=u["case_id"],mode=u["mode"],answer="",
                              latency_ms="",input_tokens="") for u in uploads)
    print(f"Wrote {len(uploads)} answer-free prompts to {target}")
    print("Open uploads_local.json to see required attachments; never upload the answer key.")
    print("Fill predictions.csv with responses from fresh, independent model trials.")


if __name__=="__main__":
    main()
