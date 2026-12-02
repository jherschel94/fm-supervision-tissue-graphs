import argparse
import pickle
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from skimage import io, color, img_as_float

from main import (run_slic, extract_superpixel_features, build_superpixel_graph,
                  load_embedding_model, extract_cnn_embeddings_per_superpixel,
                  prepare_variable_size_crops, prepare_fixed_scale_crops)
from build_bracs_graphs import FEATURE_COLUMNS, graph_to_arrays_with_edge_attr
import bcss_utils as bu

def load_rgb(path):
    image = io.imread(str(path))
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    return np.ascontiguousarray(image[..., :3].astype(np.uint8))

def load_mask(path):
    m = io.imread(str(path))
    if m.ndim == 3:
        if not (np.array_equal(m[..., 0], m[..., 1]) and np.array_equal(m[..., 0], m[..., -1])):
            raise ValueError(f"{path}: mask has differing channels -- expected a single-channel "
                             f"label-code mask, not a colour rendering")
        m = m[..., 0]
    if m.max() > max(bu.BCSS_CODES):
        raise ValueError(f"{path}: mask value {m.max()} exceeds the largest BCSS code "
                         f"({max(bu.BCSS_CODES)}) -- is this a colour-coded mask?")
    return m.astype(np.uint8)

def segment(image, params):
    h, w = image.shape[:2]
    n_segments = max(1, int(round(h * w / params["target_area"])))
    return run_slic(image, n_segments=n_segments, compactness=params["slic_compactness"]), n_segments

def node_label_stats(labels, cls_map, n_nodes, n_classes, min_labeled_frac):
    lab = labels.ravel().astype(np.int64)
    cls = cls_map.ravel().astype(np.int64)
    n_pix = np.bincount(lab, minlength=n_nodes)
    keep = cls != bu.IGNORE
    hist = np.bincount(lab[keep] * n_classes + cls[keep],
                       minlength=n_nodes * n_classes).reshape(n_nodes, n_classes)
    labelled = hist.sum(1)
    node_y = np.where(labelled >= min_labeled_frac * np.maximum(n_pix, 1), hist.argmax(1), -1)
    node_y[labelled == 0] = -1
    return node_y.astype(np.int64), hist.astype(np.int32), n_pix.astype(np.int32)

def process_one(args):
    img_path, mask_path, params = args
    try:
        image = load_rgb(img_path)
        mask = load_mask(mask_path)
        if mask.shape != image.shape[:2]:
            raise ValueError(f"mask {mask.shape} and image {image.shape[:2]} differ in size")
        labels, n_segments = segment(image, params)
        n_nodes = int(labels.max()) + 1
        if len(np.unique(labels)) != n_nodes:
            raise ValueError("SLIC labels are not contiguous 0..n-1")

        lab_img = color.rgb2lab(img_as_float(image))
        features_df = extract_superpixel_features(image, labels, lab_img=lab_img)
        graph = build_superpixel_graph(labels, features_df)
        X, edge_index, edge_attr = graph_to_arrays_with_edge_attr(graph, FEATURE_COLUMNS)
        n_nan = int(np.isnan(X).sum())
        X = np.nan_to_num(X, nan=0.0)

        cls_map = params["lut"][mask]
        node_y, node_hist, node_npix = node_label_stats(
            labels, cls_map, n_nodes, len(bu.CLASS_NAMES), params["min_labeled_frac"])

        sample = {
            "x": X, "edge_index": edge_index, "edge_attr": edge_attr,
            "y": -1,
            "node_y": node_y, "node_hist": node_hist, "node_npix": node_npix,
            "path": str(img_path), "mask_path": str(mask_path),
            "split": bu.split_of(img_path.name), "site": bu.site_of(img_path.name),
            "n_nodes": n_nodes, "n_segments_requested": n_segments,
            "image_shape": tuple(image.shape[:2]), "n_nan_imputed": n_nan,
        }
        if params["tan_crops"]:
            ordered, crops, masks = prepare_variable_size_crops(image, labels)
            assert ordered == list(range(n_nodes)), "regionprops order != node order"
            sample["tan_crops"], sample["tan_masks"] = crops, masks
        if params["scratch_crops"]:
            ordered, crops = prepare_fixed_scale_crops(
                image, labels, crop_size=params["scratch_crop_size"], mask_outside=True,
                fill_mode=params["fill_mode"])
            arr = np.zeros((n_nodes, *crops[0].shape), dtype=np.uint8)
            for lbl, c in zip(ordered, crops):
                arr[lbl] = c
            sample["scratch_crops"] = arr
        return sample, None
    except Exception as e:
        return None, (str(img_path), f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")

def main():
    ap = argparse.ArgumentParser(description="Build SLIC superpixel graphs with node labels for BCSS")
    ap.add_argument("bcss_root", help="Folder of the downloaded BCSS copy")
    ap.add_argument("--images-dir", default=None, help="RGB folder (auto-detected if omitted)")
    ap.add_argument("--masks-dir", default=None, help="Mask folder (auto-detected if omitted)")
    ap.add_argument("--codes-tsv", default=None, help="gtruth_codes.tsv from the BCSS repo, to verify codes")
    ap.add_argument("--out", default="bcss_graphs.pkl")
    ap.add_argument("--target-area", type=float, default=4600.0,
                    help="Target superpixel area in pixels (default 4600 = BRACS median)")
    ap.add_argument("--slic-compactness", type=float, default=20.0)
    ap.add_argument("--min-labeled-frac", type=float, default=0.5,
                    help="Node label = majority class if at least this fraction of the superpixel "
                         "is annotated with a non-ignored code, else -1 (ignored)")
    ap.add_argument("--max-images", type=int, default=None, help="Smoke test: first N images only")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--tan-crops", action="store_true")
    ap.add_argument("--scratch-crops", action="store_true")
    ap.add_argument("--scratch-crop-size", type=int, default=128)
    ap.add_argument("--cnn-embeddings", action="store_true")
    ap.add_argument("--embedding-model", choices=["resnet18", "uni", "ctranspath"], default="resnet18")
    ap.add_argument("--embedding-checkpoint", default=None)
    ap.add_argument("--embedding-batch-size", type=int, default=64)
    ap.add_argument("--fill-mode", choices=["mean", "white", "tokenpool", "context"], default="mean")
    args = ap.parse_args()

    if args.codes_tsv:
        bu.check_codes_tsv(args.codes_tsv)
        print(f"[ok] {args.codes_tsv} matches bcss_utils.BCSS_CODES")

    pairs, images_dir, masks_dir = bu.find_pairs(args.bcss_root, args.images_dir, args.masks_dir)
    if args.max_images:
        per = max(1, args.max_images // 3)
        pairs = [pr for sp in ("train", "val", "test")
                 for pr in [q for q in pairs if bu.split_of(q[0].name) == sp][:per]]
    if not pairs:
        sys.exit(f"No image/mask pairs found (images: {images_dir}, masks: {masks_dir})")
    print(f"Images: {images_dir}\nMasks:  {masks_dir}\n{len(pairs)} image/mask pairs")
    split_counts = Counter(bu.split_of(p.name) for p, _ in pairs)
    print(f"Institution split: {dict(split_counts)}")

    params = {
        "target_area": args.target_area, "slic_compactness": args.slic_compactness,
        "min_labeled_frac": args.min_labeled_frac, "lut": bu.code_lut(),
        "tan_crops": args.tan_crops, "scratch_crops": args.scratch_crops,
        "scratch_crop_size": args.scratch_crop_size, "fill_mode": args.fill_mode,
    }

    samples, failures = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, (ip, mp, params)) for ip, mp in pairs]
        for k, fut in enumerate(as_completed(futs), 1):
            s, err = fut.result()
            (samples.append(s) if s is not None else failures.append(err))
            if k % 10 == 0 or k == len(futs):
                print(f"  [{k}/{len(futs)}] {time.time() - t0:.0f}s, {len(failures)} failed", flush=True)
    samples.sort(key=lambda s: s["path"])
    for path, err in failures[:20]:
        print(f"  FAILED {path}: {err.splitlines()[0]}")

    embedding_dim = None
    if args.cnn_embeddings and samples:
        spec, device = load_embedding_model(encoder_name=args.embedding_model,
                                            checkpoint_path=args.embedding_checkpoint)
        print(f"\nExtracting {args.embedding_model} embeddings ({args.fill_mode}) ...")
        t1 = time.time()
        for i, s in enumerate(samples):
            image = load_rgb(s["path"])
            labels, _ = segment(image, params)
            if int(labels.max()) + 1 != s["n_nodes"]:
                raise RuntimeError(f"{s['path']}: SLIC not reproducible ({labels.max() + 1} vs {s['n_nodes']})")
            s["cnn_embedding"] = extract_cnn_embeddings_per_superpixel(
                image, labels, batch_size=args.embedding_batch_size, spec=spec, device=device,
                crop_mode="fixed_scale", mask_outside=True, fill_mode=args.fill_mode)
            embedding_dim = s["cnn_embedding"].shape[1]
            if (i + 1) % 10 == 0 or i + 1 == len(samples):
                print(f"  [{i + 1}/{len(samples)}] {time.time() - t1:.0f}s", flush=True)

    print("\nSummary per split (images / superpixels / labelled superpixels / class counts):")
    for split in ["train", "val", "test"]:
        ss = [s for s in samples if s["split"] == split]
        ys = np.concatenate([s["node_y"] for s in ss]) if ss else np.zeros(0, int)
        counts = {bu.CLASS_NAMES[c]: int((ys == c).sum()) for c in range(len(bu.CLASS_NAMES))}
        print(f"  {split:5s}: {len(ss):3d} images, {len(ys):7d} superpixels, "
              f"{int((ys >= 0).sum()):7d} labelled, {counts}")
    n = [s["n_nodes"] for s in samples]
    print(f"Superpixels per image: min={min(n)}, median={int(np.median(n))}, max={max(n)}")
    npix = np.concatenate([s["node_npix"] for s in samples])
    print(f"Superpixel size (px): median={int(np.median(npix))}, mean={npix.mean():.0f}")

    out = {
        "samples": samples, "label_map": {c: i for i, c in enumerate(bu.CLASS_NAMES)},
        "class_names": bu.CLASS_NAMES, "task": "node", "feature_columns": FEATURE_COLUMNS,
        "params": {k: v for k, v in params.items() if k != "lut"} | {
            "embedding_model": args.embedding_model if args.cnn_embeddings else None},
        "cnn_embedding_dim": embedding_dim,
    }
    with open(args.out, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nSaved {len(samples)} graphs -> {args.out}")

if __name__ == "__main__":
    main()
