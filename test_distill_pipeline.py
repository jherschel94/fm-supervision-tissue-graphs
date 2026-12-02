import argparse
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable

def run(cmd, cwd):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit(f"FAILED: {' '.join(map(str, cmd))}")
    return r.stdout

def make_fake_bcss(root, n_per_split=4, size=192, seed=0):
    from skimage import io
    rng = np.random.default_rng(seed)
    img_dir, mask_dir = root / "rgbs_colorNormalized", root / "masks"
    img_dir.mkdir(parents=True); mask_dir.mkdir()
    sites = {"train": ["A2", "AR"], "val": ["BH"], "test": ["OL"]}
    colours = {1: (150, 40, 120), 2: (230, 150, 190), 3: (60, 30, 140), 4: (200, 120, 120), 9: (245, 245, 245)}
    k = 0
    for split, ss in sites.items():
        for j in range(n_per_split):
            site = ss[j % len(ss)]
            mask = np.zeros((size, size), np.uint8)
            q = size // 2
            codes = rng.permutation([1, 2, 3, 4])
            for (y, x), c in zip([(0, 0), (0, q), (q, 0), (q, q)], codes):
                mask[y:y + q, x:x + q] = c
            mask[:12, :] = 0
            mask[q - 20:q + 20, q - 20:q + 20] = 9
            img = np.zeros((size, size, 3), np.float32)
            for c, col in colours.items():
                img[mask == c] = col
            img[mask == 0] = (240, 240, 240)
            img = np.clip(img + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)
            name = f"TCGA-{site}-{k:04d}-DX1_xmin0_ymin0_MPP-0.2500"
            io.imsave(img_dir / f"{name}.png", img, check_contrast=False)
            io.imsave(mask_dir / f"{name}.png", mask, check_contrast=False)
            k += 1

def fake_teachers(tan_pkl, out_pkls, dim=64, seed=0):
    with open(tan_pkl, "rb") as f:
        data = pickle.load(f)
    rng = np.random.default_rng(seed)
    proto = rng.normal(size=(6, dim)).astype(np.float32)
    for k, path in enumerate(out_pkls):
        offset = rng.normal(size=dim).astype(np.float32)
        samples = []
        for s in data["samples"]:
            y = np.where(s["node_y"] >= 0, s["node_y"], 5)
            emb = proto[y] + 0.5 * offset + 0.3 * rng.normal(size=(len(y), dim)).astype(np.float32)
            samples.append({k2: v for k2, v in s.items() if k2 not in ("tan_crops", "tan_masks")}
                           | {"cnn_embedding": emb})
        out = {**{k2: v for k2, v in data.items() if k2 != "samples"}, "samples": samples,
               "params": {**data["params"], "fill_mode": ["mean", "white"][k], "embedding_model": "fake"}}
        with open(path, "wb") as f:
            pickle.dump(out, f)

def as_graph_task(src, dst, cv):
    with open(src, "rb") as f:
        data = pickle.load(f)
    for i, s in enumerate(data["samples"]):
        s["y"] = i % 2
        if cv:
            s.pop("split")
    data["task"] = "graph"
    data["label_map"] = {"a": 0, "b": 1}
    with open(dst, "wb") as f:
        pickle.dump(data, f)

def test_tokenpool():
    import torch
    import torch.nn as nn
    from main import extract_tokenpool_embeddings_per_superpixel
    from foundation_encoders import FoundationEncoderSpec

    class FakeViT(nn.Module):
        num_prefix_tokens = 1

        def __init__(self):
            super().__init__()
            self.patch_embed = type("P", (), {"patch_size": (16, 16)})()
            self.proj = nn.Conv2d(3, 8, 16, 16)

        def forward_features(self, x):
            t = self.proj(x).flatten(2).transpose(1, 2)
            return torch.cat([torch.zeros(x.shape[0], 1, 8), t], 1)

    torch.manual_seed(0)
    vit = FakeViT().eval()
    spec = FoundationEncoderSpec(model=vit, input_size=64, mean=(0.5,) * 3, std=(0.5,) * 3,
                                 embedding_dim=8, name="fake")
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    labels = np.zeros((96, 128), int)
    labels[:, 64:] = 1
    labels[40:60, 10:30] = 2
    emb = extract_tokenpool_embeddings_per_superpixel(image, labels, spec, torch.device("cpu"), batch_size=2)
    from skimage.measure import regionprops
    r = [p for p in regionprops(labels + 1) if p.label == 3][0]
    cy, cx = (int(round(c)) for c in r.centroid)
    y0, x0 = max(0, min(cy - 32, 96 - 64)), max(0, min(cx - 32, 128 - 64))
    crop = image[y0:y0 + 64, x0:x0 + 64]
    m = (labels[y0:y0 + 64, x0:x0 + 64] == 2).astype(np.float32)
    x = (torch.from_numpy(crop).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
    with torch.no_grad():
        tok = vit.forward_features(x[None])[0, 1:]
    w = m.reshape(4, 16, 4, 16).mean((1, 3)).reshape(-1)
    ref = (torch.from_numpy(w)[:, None] * tok).sum(0) / w.sum()
    assert np.allclose(emb[2], ref.numpy(), atol=1e-5), (emb[2], ref)
    print("[ok] token pooling matches direct computation")

def test_fill_invariance(pkl):
    import torch
    from train_tan_distill import train_tan_distill
    from train_tan_extractor import extract_embeddings_for_sample
    with open(pkl, "rb") as f:
        samples = pickle.load(f)["samples"]
    tr = [i for i, s in enumerate(samples) if s["split"] == "train"]
    va = [i for i, s in enumerate(samples) if s["split"] == "val"]
    model, _ = train_tan_distill(samples, tr, va, torch.device("cpu"), num_classes=5,
                                 teacher_keys=["uni_mean", "uni_white"], epochs=1, patience=1,
                                 num_workers=0, verbose=False)
    s = samples[va[0]]
    e1 = extract_embeddings_for_sample(model, s, torch.device("cpu"))
    rng = np.random.default_rng(1)
    crops = []
    for c, m in zip(s["tan_crops"], s["tan_masks"]):
        c2 = c.copy()
        c2[~m] = rng.integers(0, 255, (int((~m).sum()), 3))
        crops.append(c2)
    e2 = extract_embeddings_for_sample(model, {**s, "tan_crops": crops}, torch.device("cpu"))
    assert np.array_equal(e1, e2), np.abs(e1 - e2).max()
    print("[ok] distilled TAN embeddings are bit-identical under a random background")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="tan_distill_test_"))
    print(f"working dir: {tmp}")
    sys.path.insert(0, str(HERE))
    try:
        test_tokenpool()
        make_fake_bcss(tmp / "BCSS")
        out = run([PY, HERE / "build_bcss_graphs.py", tmp / "BCSS", "--out", tmp / "bcss_tan.pkl",
                   "--tan-crops", "--target-area", "600", "--workers", "2"], tmp)
        print(out[-900:])
        fake_teachers(tmp / "bcss_tan.pkl", [tmp / "t_mean.pkl", tmp / "t_white.pkl"])
        run([PY, HERE / "attach_teacher.py", tmp / "bcss_tan.pkl", "--teacher",
             f"uni_mean={tmp / 't_mean.pkl'}", f"uni_white={tmp / 't_white.pkl'}",
             "--out", tmp / "bcss_teach.pkl"], tmp)
        test_fill_invariance(tmp / "bcss_teach.pkl")

        fast = ["--cpu", "--num-workers", "0", "--tan-epochs", "2", "--tan-patience", "2",
                "--epochs", "3", "--patience", "3", "--n-seeds", "2"]
        res = tmp / "res"
        node_runs = {
            "uni_mean": [tmp / "t_mean.pkl", "--mode", "frozen", "--class-balance"],
            "uni_mean_mlp": [tmp / "t_mean.pkl", "--mode", "frozen", "--conv-type", "mlp"],
            "tan": [tmp / "bcss_teach.pkl", "--mode", "tan", "--class-balance"],
            "tanunmasked": [tmp / "bcss_teach.pkl", "--mode", "tanunmasked", "--fill-mode", "white"],
            "tan_distill_multi": [tmp / "bcss_teach.pkl", "--mode", "tan_distill", "--teachers",
                                  "uni_mean", "uni_white"],
            "tan_distill_ce": [tmp / "bcss_teach.pkl", "--mode", "tan_distill", "--teachers",
                               "uni_mean", "--w-ce", "1", "--augment", "geometric"],
            "resnet18": [tmp / "bcss_teach.pkl", "--mode", "resnet18", "--crop-size", "64"],
            "resnet18_distill": [tmp / "bcss_teach.pkl", "--mode", "resnet18_distill", "--teachers",
                                 "uni_mean", "uni_white", "--crop-size", "64"],
            "tanunmasked_distill": [tmp / "bcss_teach.pkl", "--mode", "tanunmasked_distill",
                                    "--teachers", "uni_white"],
        }
        for name, a in node_runs.items():
            run([PY, HERE / "run_experiment.py", *a, *fast, "--out", res / f"bcss_{name}"], tmp)
            r = json.load(open(res / f"bcss_{name}" / "result.json"))
            assert r["task"] == "node" and 0 <= r["pixel_macro_dice"] <= 1, r
            cm = np.array(r["per_seed_results"][0]["pixel_confusion_matrix"])
            assert cm.sum() > 0
            print(f"[ok] bcss {name}: node acc {r['gnn_accuracy']:.3f}, pixel mDice {r['pixel_macro_dice']:.3f}")

        as_graph_task(tmp / "bcss_teach.pkl", tmp / "official.pkl", cv=False)
        for mode in (["--mode", "tan_distill", "--teachers", "uni_mean", "uni_white"], ["--mode", "tan"],
                     ["--mode", "resnet18_distill", "--teachers", "uni_mean", "--crop-size", "64"]):
            name = mode[1]
            run([PY, HERE / "run_experiment.py", tmp / "official.pkl", *mode, *fast,
                 "--out", res / f"official_{name}"], tmp)
            r = json.load(open(res / f"official_{name}" / "result.json"))
            assert r["task"] == "graph" and "gnn_accuracy_std" in r
            print(f"[ok] official-split graph task {name}: acc {r['gnn_accuracy']:.3f}")

        as_graph_task(tmp / "bcss_teach.pkl", tmp / "cv.pkl", cv=True)
        cv = ["--n-splits", "2", "--n-repeats", "1", "--tan-val-fraction", "0.34", "--val-fraction", "0.34"]
        for mode in (["--mode", "tan_distill", "--teachers", "uni_mean"],
                     ["--mode", "tanunmasked_distill", "--teachers", "uni_mean"], ["--mode", "tan"]):
            run([PY, HERE / "run_experiment.py", tmp / "cv.pkl", *mode, *fast, *cv,
                 "--out", res / f"cv_{mode[1]}"], tmp)
        print("[ok] cross-validation runs finished")

        results = [f"{p.parent.name}={p}" for p in sorted(res.glob("*/result.json"))]
        results += [f"{p.parent.name}={p}" for p in sorted(res.glob("*/paired_results.csv"))]
        print(run([PY, HERE / "gather_results.py", "--results", *results, "--out", res / "summary.csv"], tmp))
        print("\nALL TESTS PASSED")
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
