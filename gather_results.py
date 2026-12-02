import argparse
import json

import numpy as np
import pandas as pd

METRICS = ["gnn_accuracy", "gnn_macro_f1", "gnn_balanced_accuracy", "gnn_weighted_f1",
           "pixel_accuracy", "pixel_macro_dice"]

def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=float)
    support = cm.sum(1)
    tp = np.diag(cm)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    pred = cm.sum(0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp),
                   where=(precision + recall) > 0)
    present = support > 0
    return {"gnn_balanced_accuracy": float(recall[present].mean()),
            "gnn_weighted_f1": float((f1 * support).sum() / support.sum())}

def load(path):
    if path.endswith(".csv"):
        df = pd.read_csv(path)
        row = {"n_runs": len(df), "protocol": "cv"}
        for m in METRICS:
            if m in df:
                row[m], row[m + "_std"] = df[m].mean(), df[m].std()
        return row
    with open(path) as f:
        r = json.load(f)
    runs = r.get("per_seed_results", [r])
    for x in runs:
        if r.get("task", "graph") == "graph" and "confusion_matrix" in x and "gnn_balanced_accuracy" not in x:
            x.update(metrics_from_cm(x["confusion_matrix"]))
    row = {"n_runs": len(runs), "protocol": "official"}
    for m in METRICS:
        vals = [x[m] for x in runs if m in x]
        if vals:
            row[m], row[m + "_std"] = float(np.mean(vals)), float(np.std(vals))
    return row

def main():
    ap = argparse.ArgumentParser(description="Collect result files into one summary table")
    ap.add_argument("--results", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--out", default="summary.csv")
    args = ap.parse_args()
    rows = []
    for item in args.results:
        name, path = item.split("=", 1)
        rows.append({"name": name, **load(path), "path": path})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    show = df[["name", "protocol", "n_runs"]].copy()
    for m in METRICS:
        if m in df:
            show[m] = [f"{100 * a:.1f} +/- {100 * b:.1f}" if pd.notna(a) else ""
                       for a, b in zip(df[m], df[m + "_std"])]
    print(show.to_string(index=False))
    print(f"\nsaved -> {args.out}")

if __name__ == "__main__":
    main()
