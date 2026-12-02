import argparse
import pickle
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Check that graph pickles share the same superpixel segmentation")
    ap.add_argument("reference")
    ap.add_argument("others", nargs="+")
    args = ap.parse_args()
    ref = {s["path"]: s for s in pickle.load(open(args.reference, "rb"))["samples"]}
    ok = True
    for p in args.others:
        samples = pickle.load(open(p, "rb"))["samples"]
        bad = [s["path"] for s in samples if s["path"] not in ref or ref[s["path"]]["n_nodes"] != s["n_nodes"]
               or not np.array_equal(ref[s["path"]]["edge_index"], s["edge_index"])]
        bad += [] if len(samples) == len(ref) else ["<different number of images>"]
        print(f"{p}: {len(samples)} images, {len(bad)} mismatches")
        ok &= not bad
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
