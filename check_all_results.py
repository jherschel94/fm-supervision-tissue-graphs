import csv, glob, json
import numpy as np
import os
RESULTS = os.environ.get("RESULTS", "results")

METRICS = ["gnn_accuracy", "gnn_macro_f1", "gnn_balanced_accuracy", "gnn_weighted_f1",
           "pixel_accuracy", "pixel_macro_dice"]

def load(run):
    jl = f"{RESULTS}/{run}/seeds_done.jsonl"
    cs = f"{RESULTS}/{run}/paired_results.csv"
    try:
        rows = [json.loads(l) for l in open(jl) if l.strip()]
        return "seeds", sorted(rows, key=lambda r: r["seed"]), "seed"
    except FileNotFoundError:
        rows = list(csv.DictReader(open(cs)))
        return "folds", sorted(rows, key=lambda r: int(r["split"])), "split"

runs = sorted({os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{RESULTS}/*/seeds_done.jsonl")
               + glob.glob(f"{RESULTS}/*/paired_results.csv")})
out = []
for run in runs:
    kind, rows, key = load(run)
    out.append(f"\n=== {run}  ({len(rows)} {kind})")
    for m in METRICS:
        vals = np.array([100 * float(r[m]) for r in rows if m in r and r[m] not in ("", None)])
        if len(vals) == 0:
            continue
        sd = vals.std(ddof=1) if kind == "folds" else vals.std()
        out.append(f"  {m:24s} {vals.mean():6.2f} +- {sd:5.2f}   per {kind[:-1]}: "
                   + " ".join(f"{v:.1f}" for v in vals))
    out.append(f"  {kind} ids: {[r[key] for r in rows]}")

for kind in ["tan_distill_multi", "tan"]:
    per = []
    for f in sorted(glob.glob(f"{RESULTS}/xfer_bracs2bach_{kind}_s*/paired_results.csv")):
        d = list(csv.DictReader(open(f)))
        per.append([100*np.mean([float(r["gnn_accuracy"]) for r in d]),
                    100*np.mean([float(r["gnn_macro_f1"]) for r in d])])
    per = np.array(per)
    if len(per):
        out.append(f"\n=== xfer_bracs2bach_{kind}  (mean over {len(per)} encoders x 15 folds)")
        out.append(f"  acc {per[:,0].mean():.2f} +- {per[:,0].std():.2f} | macro-F1 {per[:,1].mean():.2f} "
                   f"+- {per[:,1].std():.2f}   per encoder: "
                   + "  ".join(f"{a:.1f}/{f:.1f}" for a, f in per))

text = "\n".join(out)
print(text)
open(os.path.join(RESULTS, "all_results.txt"), "w").write(text)
print(f"\nsaved -> {RESULTS}/all_results.txt")
