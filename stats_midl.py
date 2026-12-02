import csv, json, glob
import numpy as np
from scipy import stats
import os
RESULTS = os.environ.get("RESULTS", "results")

def seeds(name, key):
    return np.array([json.loads(l)[key] for l in open(f"{RESULTS}/{name}/seeds_done.jsonl") if l.strip()])

def folds(pattern, key):
    runs = []
    for f in sorted(glob.glob(f"{RESULTS}/{pattern}/paired_results.csv")):
        rows = sorted(csv.DictReader(open(f)), key=lambda r: int(r["split"]))
        runs.append([float(r[key]) for r in rows])
    return np.mean(runs, axis=0)

def nb(a, b, J=15, ratio=80 / 320):
    d = a - b
    t = d.mean() / np.sqrt(np.var(d, ddof=1) * (1 / J + ratio))
    return d.mean(), 2 * stats.t.sf(abs(t), df=J - 1)

def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out

groups = {
    "BRACS (Welch, seeds)": [("bracs_tan_distill_multi", "bracs_tan"),
                             ("bracs_resnet18_distill_multi", "bracs_resnet18"),
                             ("bracs_tan_distill_multi", "bracs_resnet18_distill_multi"),
                             ("bracs_tan_distill_mean", "bracs_tan_distill_white"),
                             ("bracs_tan_distill_multi", "bracs_tan_distill_mean")],
    "BCSS (Welch, seeds)": [("bcss_tan_distill_multi", "bcss_tan"),
                            ("bcss_resnet18_distill_multi", "bcss_resnet18"),
                            ("bcss_tan_distill_multi", "bcss_resnet18_distill_multi"),
                            ("bcss_tan_distill_mean", "bcss_tan_distill_white"),
                            ("xfer_bracs2bcss_tan_distill_multi", "xfer_bracs2bcss_tan")],
    "BACH (Nadeau-Bengio, folds)": [("bach_tan_distill_multi", "bach_tan"),
                                    ("bach_tan_distill_multi", "bach_uni_mean"),
                                    ("xfer_bracs2bach_tan_distill_multi_s*", "xfer_bracs2bach_tan_s*"),
                                    ("bach_resnet18_distill_multi", "bach_resnet18"),
                                    ("bach_tan_distill_multi", "bach_resnet18_distill_multi")],
}
for key in ["gnn_accuracy", "gnn_macro_f1"]:
    print(f"\n######## {key}")
    for gname, pairs in groups.items():
        rows = []
        for a, b in pairs:
            if "BACH" in gname:
                d, p = nb(folds(a, key), folds(b, key))
            else:
                x, y = seeds(a, key), seeds(b, key)
                d, p = x.mean() - y.mean(), stats.ttest_ind(x, y, equal_var=False).pvalue
            rows.append((a, b, d, p))
        adj = holm(np.array([r[3] for r in rows]))
        print(f"--- {gname}")
        for (a, b, d, p), pa in zip(rows, adj):
            print(f"  {a.replace('_s*', '') + '  vs  ' + b.replace('_s*', ''):70s} {100 * d:+6.1f} pp   p={p:.3f}   Holm={pa:.3f}")
