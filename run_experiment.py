import argparse
import gc
import hashlib
import resource
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from train_tan_distill import train_tan_distill, extract_student_embeddings

STUDENT_MODES = {"tan", "tan_distill", "tanunmasked", "tanunmasked_distill", "resnet18", "resnet18_distill",
                 "frozen_student"}

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def student_kind(mode):
    if mode.startswith("resnet18"):
        return "resnet18"
    return "tanunmasked" if mode.startswith("tanunmasked") else "tan"

def train_student(samples, train_idx, val_idx, num_classes, task, args, device, verbose):
    distill = args.mode.endswith("_distill")
    kind = student_kind(args.mode)
    w_distill = 1.0 if distill else 0.0
    w_ce = args.w_ce if distill else 1.0
    label_source = ("node" if task == "node" else "image") if w_ce > 0 else None
    model, info = train_tan_distill(
        samples, train_idx, val_idx, device, num_classes=num_classes,
        teacher_keys=args.teachers if distill else [], w_distill=w_distill, w_ce=w_ce,
        label_source=label_source, student=kind, fill_mode=args.fill_mode, crop_size=args.crop_size,
        max_batch_pixels=args.max_batch_pixels,
        epochs=args.tan_epochs, patience=args.tan_patience, batch_size=args.tan_batch_size,
        lr=args.tan_lr, weight_decay=args.tan_weight_decay, augment=args.augment,
        class_balance=args.class_balance, num_workers=args.num_workers, verbose=verbose)
    return model, kind, info

_STUDENT_CACHE = {}

def frozen_student_embeddings(samples, indices, args, device):
    import gc
    from tissue_aware_network import TissueAwareNetwork
    key = args.student_ckpt
    if key not in _STUDENT_CACHE:
        state = torch.load(key, map_location="cpu")
        heads = sorted((k for k in state if k.startswith("classifier.") and k.endswith(".weight")),
                       key=lambda k: int(k.split(".")[1]))
        model = TissueAwareNetwork(state[heads[-1]].shape[0]).to(device)
        model.load_state_dict(state)
        model.eval()
        print(f"frozen student {key}: extracting embeddings for {len(samples)} images")
        _STUDENT_CACHE[key] = {i: extract_student_embeddings(model, samples[i], device, kind="tan")
                               for i in range(len(samples))}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    embs = _STUDENT_CACHE[key]
    fold = list(samples)
    for i in indices:
        fold[i] = {**samples[i], "cnn_embedding": embs[i]}
    return fold

def node_embeddings(samples, indices, args, device, train_idx, val_idx, num_classes, task, verbose):
    if args.mode == "frozen_student":
        return frozen_student_embeddings(samples, indices, args, device), None
    fold = list(samples)
    if args.mode == "frozen":
        if args.embedding_key != "cnn_embedding":
            for i in indices:
                fold[i] = {**samples[i], "cnn_embedding": samples[i][args.embedding_key]}
        return fold, None
    model, kind, info = train_student(samples, train_idx, val_idx, num_classes, task, args, device, verbose)
    if args.save_students:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), Path(args.out) / f"student_{args._run_tag}.pt")
    for i in indices:
        emb = extract_student_embeddings(model, samples[i], device, kind=kind, fill_mode=args.fill_mode,
                                         crop_size=args.crop_size)
        fold[i] = {**samples[i], "cnn_embedding": emb}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return fold, {"student_epochs": info["epochs_run"], "student_best_val_loss": info["best_val_loss"]}

def graph_classifier(fold, gnn_train_idx, gnn_val_idx, test_idx, num_classes, args, device):
    from train_gnn_kfold import train_model, evaluate_model
    model_kwargs = dict(hidden_channels=args.hidden_channels, num_layers=args.num_layers,
                        dropout=args.dropout, conv_type=args.conv_type)
    train_kwargs = dict(batch_size=args.batch_size, lr=args.lr, epochs=args.epochs,
                        patience=args.patience, use_cnn_embeddings=True, use_tan_features=False)
    model, emb_red, tan_red, _, epochs_run = train_model(
        fold, gnn_train_idx, gnn_val_idx, num_classes, model_kwargs, train_kwargs, device)
    trues, preds = evaluate_model(model, fold, test_idx, device, args.batch_size,
                                  embedding_reducer=emb_red, tan_reducer=tan_red)
    return {"gnn_accuracy": float(accuracy_score(trues, preds)),
            "gnn_macro_f1": float(f1_score(trues, preds, average="macro")),
            "gnn_balanced_accuracy": float(balanced_accuracy_score(trues, preds)),
            "gnn_weighted_f1": float(f1_score(trues, preds, average="weighted")),
            "confusion_matrix": confusion_matrix(trues, preds, labels=list(range(num_classes))).tolist(),
            "gnn_epochs_run": epochs_run}

def node_classifier(fold, train_idx, val_idx, test_idx, num_classes, args, device):
    from node_gnn import train_node_gnn, evaluate_node_gnn
    model, scaler, epochs_run = train_node_gnn(
        fold, train_idx, val_idx, num_classes, device, conv_type=args.conv_type,
        hidden_channels=args.hidden_channels, num_layers=args.num_layers, dropout=args.dropout,
        lr=args.lr, epochs=args.epochs, patience=args.patience, batch_size=args.node_batch_size,
        class_balance=args.class_balance)
    m = evaluate_node_gnn(model, scaler, fold, test_idx, num_classes, device)
    return {**m, "gnn_accuracy": m["node_accuracy"], "gnn_macro_f1": m["node_macro_f1"],
            "gnn_epochs_run": epochs_run}

def run_cv(samples, num_classes, args, device):
    labels_all = np.array([s["y"] for s in samples])
    splits = list(RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats,
                                          random_state=args.seed).split(np.zeros(len(labels_all)), labels_all))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    csv = out / "paired_results.csv"
    rows, done = [], set()
    if csv.exists() and not args.restart:
        prev = pd.read_csv(csv)
        rows, done = prev.to_dict("records"), set(prev["split"])
        print(f"[resume] {len(done)} folds already done in {csv}")
    seed_everything(args.seed)
    t0 = time.time()
    n_new = 0
    for k, (train_idx, test_idx) in enumerate(splits):
        if k in done:
            continue
        if args.max_new and n_new >= args.max_new:
            break
        n_new += 1
        rep, fold_i = divmod(k, args.n_splits)
        tl = labels_all[train_idx]
        st_train, st_val = train_test_split(train_idx, test_size=args.tan_val_fraction, stratify=tl,
                                            random_state=args.seed + k)
        g_train, g_val = train_test_split(train_idx, test_size=args.val_fraction, stratify=tl,
                                          random_state=args.seed + k)
        args._run_tag = f"split{k}"
        print(f"\n[split {k + 1}/{len(splits)}] repeat {rep}, fold {fold_i}: {args.mode}")
        fold, sinfo = node_embeddings(samples, np.concatenate([train_idx, test_idx]), args, device,
                                      st_train, st_val, num_classes, "graph", args.verbose)
        res = graph_classifier(fold, g_train, g_val, test_idx, num_classes, args, device)
        del fold
        gc.collect()
        torch.cuda.empty_cache()
        rows.append({"split": k, "repeat": rep, "fold": fold_i, "n_train": len(train_idx),
                     "n_test": len(test_idx), "gnn_accuracy": res["gnn_accuracy"],
                     "gnn_macro_f1": res["gnn_macro_f1"], "gnn_balanced_accuracy": res["gnn_balanced_accuracy"],
                     "gnn_weighted_f1": res["gnn_weighted_f1"], "gnn_epochs_run": res["gnn_epochs_run"],
                     **(sinfo or {}),
                     "test_paths_hash": hashlib.md5("|".join(sorted(samples[i]["path"] for i in test_idx))
                                                    .encode()).hexdigest()})
        pd.DataFrame(rows).sort_values("split").to_csv(csv, index=False)
        print(f"[split {k + 1}/{len(splits)}] acc={res['gnn_accuracy']:.3f} "
              f"macro-F1={res['gnn_macro_f1']:.3f} ({time.time() - t0:.0f}s total)")
    df = pd.DataFrame(rows).sort_values("split")
    print(f"\n{args.mode}: accuracy {df.gnn_accuracy.mean():.4f} +/- {df.gnn_accuracy.std():.4f}, "
          f"macro-F1 {df.gnn_macro_f1.mean():.4f} +/- {df.gnn_macro_f1.std():.4f} over {len(df)} folds")
    print(f"saved -> {csv}")

def run_official(samples, num_classes, task, args, device):
    idx = {sp: [i for i, s in enumerate(samples) if s["split"] == sp] for sp in ("train", "val", "test")}
    print("split sizes: " + ", ".join(f"{k}={len(v)}" for k, v in idx.items()))
    if not all(idx.values()):
        raise ValueError("empty train/val/test split")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    partial = out / "seeds_done.jsonl"
    per_seed = []
    if partial.exists() and not args.restart:
        per_seed = [json.loads(l) for l in partial.read_text().splitlines() if l.strip()]
        print(f"[resume] seeds already done: {[r['seed'] for r in per_seed]}")
    done = {r["seed"] for r in per_seed}
    for seed in range(args.seed, args.seed + args.n_seeds):
        if seed in done:
            continue
        seed_everything(seed)
        args._run_tag = f"seed{seed}"
        print(f"\n[seed {seed}] {args.mode} ({task} task)")
        fold, sinfo = node_embeddings(samples, idx["train"] + idx["val"] + idx["test"], args, device,
                                      idx["train"], idx["val"], num_classes, task, args.verbose)
        if task == "node":
            res = node_classifier(fold, idx["train"], idx["val"], idx["test"], num_classes, args, device)
        else:
            res = graph_classifier(fold, idx["train"], idx["val"], idx["test"], num_classes, args, device)
        res = {"seed": seed, **res, **(sinfo or {})}
        per_seed.append(res)
        per_seed.sort(key=lambda r: r["seed"])
        extra = (f" pixel-acc={res['pixel_accuracy']:.3f} pixel-mDice={res['pixel_macro_dice']:.3f}"
                 if task == "node" else "")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        print(f"[seed {seed}] acc={res['gnn_accuracy']:.3f} macro-F1={res['gnn_macro_f1']:.3f}{extra} "
              f"(peak RAM {peak:.1f} GB)", flush=True)
        with open(partial, "a") as fh:
            fh.write(json.dumps(res) + "\n")
        del fold, res
        gc.collect()
        torch.cuda.empty_cache()

    summary = {"mode": args.mode, "task": task, "teachers": args.teachers, "conv_type": args.conv_type,
               "fill_mode": args.fill_mode, "embedding_key": args.embedding_key, "n_seeds": args.n_seeds,
               "n_train": len(idx["train"]), "n_val": len(idx["val"]), "n_test": len(idx["test"])}
    keys = ["gnn_accuracy", "gnn_macro_f1"] + (["pixel_accuracy", "pixel_macro_dice"] if task == "node"
                                               else ["gnn_balanced_accuracy", "gnn_weighted_f1"])
    for k in keys:
        v = np.array([r[k] for r in per_seed])
        summary[k], summary[k + "_std"] = float(v.mean()), float(v.std())
    summary["per_seed_results"] = per_seed
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "result.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + ", ".join(f"{k}={summary[k]:.4f}+/-{summary[k + '_std']:.4f}" for k in keys))
    print(f"saved -> {out / 'result.json'}")

def main():
    ap = argparse.ArgumentParser(description="Train and evaluate one encoder configuration")
    ap.add_argument("dataset")
    ap.add_argument("--mode", required=True,
                    choices=["frozen", "tan", "tan_distill", "tanunmasked", "tanunmasked_distill",
                             "resnet18", "resnet18_distill", "frozen_student"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--teachers", nargs="+", default=[],
                    help="teacher keys attached by attach_teacher.py; several are averaged")
    ap.add_argument("--w-ce", type=float, default=0.0,
                    help="distill modes: weight of an additional cross-entropy term (default 0)")
    ap.add_argument("--embedding-key", default="cnn_embedding", help="frozen mode: node feature key")
    ap.add_argument("--fill-mode", choices=["mean", "white"], default="mean",
                    help="fill outside the superpixel for TAN-unmasked and ResNet18 students")
    ap.add_argument("--crop-size", type=int, default=128, help="ResNet18 student input size")
    ap.add_argument("--max-batch-pixels", type=int, default=0,
                    help="TAN students: cap a batch at this many padded pixels (0 = off; 8000000 for BACH)")
    ap.add_argument("--student-ckpt", default=None,
                    help="frozen_student: a TAN state_dict saved with --save-students (student_seedN.pt)")
    ap.add_argument("--augment", choices=["full", "geometric", "none"], default="full")
    ap.add_argument("--class-balance", action="store_true",
                    help="inverse-frequency class weights in student CE and node GNN (recommended for BCSS)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--tan-val-fraction", type=float, default=0.15)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--tan-epochs", type=int, default=75)
    ap.add_argument("--tan-patience", type=int, default=15)
    ap.add_argument("--tan-batch-size", type=int, default=16)
    ap.add_argument("--tan-lr", type=float, default=1e-4)
    ap.add_argument("--tan-weight-decay", type=float, default=1e-3)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--conv-type", choices=["gat", "sage", "gin", "mlp"], default="gat",
                    help="'mlp' (node task only) = same classifier without graph context")
    ap.add_argument("--hidden-channels", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16, help="graphs per batch (graph task)")
    ap.add_argument("--node-batch-size", type=int, default=4, help="graphs per batch (node task)")
    ap.add_argument("--save-students", action="store_true")
    ap.add_argument("--restart", action="store_true", help="CV: ignore an existing paired_results.csv")
    ap.add_argument("--max-new", type=int, default=0,
                    help="CV: stop after this many new folds (0 = all); used to run each fold in its own process")
    ap.add_argument("--verbose", action="store_true", help="print student training epochs")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    with open(args.dataset, "rb") as f:
        data = pickle.load(f)
    samples = data["samples"]
    keep = {f"teacher_{k}" for k in args.teachers} if args.mode.endswith("_distill") else set()
    dropped = sorted({k for s in samples for k in s if k.startswith("teacher_") and k not in keep})
    for s in samples:
        for k in dropped:
            s.pop(k, None)
    if dropped:
        print(f"dropped unused teachers from memory: {dropped}")
    gc.collect()
    num_classes = len(data["label_map"])
    task = data.get("task", "graph")
    protocol = "official" if "split" in samples[0] else "cv"
    print(f"{args.dataset}: {len(samples)} images, {num_classes} classes, task={task}, "
          f"protocol={protocol}, mode={args.mode}, device={device}")

    if args.mode in STUDENT_MODES and "tan_crops" not in samples[0]:
        raise ValueError(f"--mode {args.mode} needs a pickle built with --tan-crops")
    if args.mode.endswith("_distill"):
        missing = [k for k in args.teachers if f"teacher_{k}" not in samples[0]]
        if not args.teachers or missing:
            raise ValueError(f"--teachers missing or not attached ({missing}); "
                             f"available: {[k[8:] for k in samples[0] if k.startswith('teacher_')]}")
    if args.mode == "frozen" and args.embedding_key not in samples[0]:
        raise ValueError(f"--embedding-key {args.embedding_key!r} not in samples")
    if args.mode == "frozen_student" and not (args.student_ckpt and Path(args.student_ckpt).exists()):
        raise ValueError(f"--mode frozen_student needs an existing --student-ckpt (got {args.student_ckpt!r})")
    if args.conv_type == "mlp" and task != "node":
        raise ValueError("--conv-type mlp is implemented for the node task only")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "config.json", "w") as f:
        json.dump({k: v for k, v in vars(args).items() if not k.startswith("_")}, f, indent=2)
    if protocol == "cv":
        if task == "node":
            raise ValueError("node task with cross-validation is not implemented")
        run_cv(samples, num_classes, args, device)
    else:
        run_official(samples, num_classes, task, args, device)

if __name__ == "__main__":
    main()
