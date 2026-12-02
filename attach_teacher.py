import argparse
import pickle

import numpy as np

def main():
    ap = argparse.ArgumentParser(description="Attach teacher embeddings to a TAN-crop graph pickle")
    ap.add_argument("tan_pickle", help="pickle built with --tan-crops")
    ap.add_argument("--teacher", nargs="+", required=True, help="name=path pairs (pickles with cnn_embedding)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--float32", action="store_true", help="store targets as float32 (default float16)")
    args = ap.parse_args()

    with open(args.tan_pickle, "rb") as f:
        data = pickle.load(f)
    samples = data["samples"]
    if "tan_crops" not in samples[0]:
        raise ValueError(f"{args.tan_pickle} has no tan_crops -- build it with --tan-crops")
    dtype = np.float32 if args.float32 else np.float16
    teachers = {}

    for item in args.teacher:
        name, path = item.split("=", 1)
        with open(path, "rb") as f:
            tdata = pickle.load(f)
        by_path = {s["path"]: s for s in tdata["samples"]}
        missing = [s["path"] for s in samples if s["path"] not in by_path]
        if missing:
            raise ValueError(f"teacher '{name}': {len(missing)} images missing, e.g. {missing[:3]}")
        for s in samples:
            t = by_path[s["path"]]
            if t["n_nodes"] != s["n_nodes"] or not np.array_equal(t["edge_index"], s["edge_index"]):
                raise ValueError(f"teacher '{name}': segmentation differs for {s['path']} "
                                 f"({t['n_nodes']} vs {s['n_nodes']} nodes) -- rebuild with identical SLIC settings")
            emb = np.asarray(t["cnn_embedding"])
            if emb.shape[0] != len(s["tan_crops"]):
                raise ValueError(f"teacher '{name}': {emb.shape[0]} embeddings vs {len(s['tan_crops'])} crops")
            if not np.isfinite(emb).all():
                raise ValueError(f"teacher '{name}': non-finite values in {s['path']}")
            s[f"teacher_{name}"] = emb.astype(dtype)
        dim = samples[0][f"teacher_{name}"].shape[1]
        teachers[name] = {"source": path, "dim": int(dim),
                          "fill_mode": tdata.get("params", {}).get("fill_mode"),
                          "embedding_model": tdata.get("params", {}).get("embedding_model")}
        print(f"attached teacher '{name}' (dim {dim}) from {path}")
        del tdata, by_path

    data["teachers"] = {**data.get("teachers", {}), **teachers}
    with open(args.out, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved {len(samples)} samples with teachers {list(teachers)} -> {args.out}")

if __name__ == "__main__":
    main()
