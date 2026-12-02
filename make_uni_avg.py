import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Average the mean-fill and white-fill UNI embeddings per superpixel")
    ap.add_argument("mean_pickle")
    ap.add_argument("white_pickle")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = pickle.load(open(args.mean_pickle, "rb"))
    white = {s["path"]: s for s in pickle.load(open(args.white_pickle, "rb"))["samples"]}
    for s in d["samples"]:
        w = white[s["path"]]
        if s["n_nodes"] != w["n_nodes"] or not np.array_equal(s["edge_index"], w["edge_index"]):
            raise SystemExit(f"segmentation differs for {s['path']}")
        s["cnn_embedding"] = 0.5 * (np.asarray(s["cnn_embedding"], np.float32)
                                    + np.asarray(w["cnn_embedding"], np.float32))
    d["params"]["fill_mode"] = "mean+white average"
    pickle.dump(d, open(args.out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved {args.out} ({len(d['samples'])} images)")


if __name__ == "__main__":
    main()
