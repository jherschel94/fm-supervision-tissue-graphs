import gc
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from tissue_aware_network import TissueAwareNetwork
from tan_unmasked import TANUnmasked, fill_outside
from scratch_cnn import ScratchCNN

STUDENTS = ("tan", "tanunmasked", "resnet18")
from train_tan_extractor import train_aug, SizeBatchSampler

def teacher_matrix(sample, teacher_keys):
    mats = [np.asarray(sample[f"teacher_{k}"], dtype=np.float32) for k in teacher_keys]
    return mats[0] if len(mats) == 1 else np.mean(mats, axis=0)

class TargetStandardizer:

    def __init__(self, samples, indices, teacher_keys):
        s1 = s2 = None
        n = 0
        for i in indices:
            t = teacher_matrix(samples[i], teacher_keys).astype(np.float64)
            s1 = t.sum(0) if s1 is None else s1 + t.sum(0)
            s2 = (t ** 2).sum(0) if s2 is None else s2 + (t ** 2).sum(0)
            n += t.shape[0]
        self.mean = (s1 / n).astype(np.float32)
        self.std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 1e-12)).astype(np.float32)
        self.dim = self.mean.shape[0]

    def __call__(self, t):
        return (t - self.mean) / self.std

def geometric_aug(img, mask):
    if random.random() > 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if random.random() > 0.5:
        img, mask = img[::-1], mask[::-1]
    k = random.randint(0, 3)
    return (np.ascontiguousarray(np.rot90(img, k, axes=(0, 1))),
            np.ascontiguousarray(np.rot90(mask, k, axes=(0, 1))))

def fixed_crop(img, m, size=128, fill_mode="mean"):
    valid = m > 0
    if valid.any():
        ys, xs = np.nonzero(valid)
        cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    else:
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
    y0, x0 = cy - size // 2, cx - size // 2
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y0 + size, img.shape[0]), min(x0 + size, img.shape[1])
    win_img, win_valid = img[sy0:sy1, sx0:sx1], valid[sy0:sy1, sx0:sx1]
    if fill_mode == "white":
        colour = np.ones(3, dtype=np.float32)
    elif win_valid.any():
        colour = win_img[win_valid].mean(0).astype(np.float32)
    else:
        colour = (img[valid].mean(0) if valid.any() else img.reshape(-1, 3).mean(0)).astype(np.float32)
    canvas = np.empty((size, size, 3), dtype=np.float32)
    canvas[:] = colour
    if sy1 > sy0 and sx1 > sx0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = np.where(win_valid[..., None], win_img, colour)
    return canvas

class DistillCropDataset(Dataset):

    def __init__(self, samples, indices, teacher_keys, standardizer, label_source,
                 augment="full", masked=True, fill_mode="mean", student=None, crop_size=128):
        self.student = student or ("tan" if masked else "tanunmasked")
        self.masked = self.student == "tan"
        self.samples, self.fill_mode, self.augment, self.crop_size = samples, fill_mode, augment, crop_size
        self.items, self.sizes, self.targets, self.labels = [], [], {}, {}
        self.dims = []
        for i in indices:
            s = samples[i]
            n = len(s["tan_crops"])
            if teacher_keys:
                self.targets[i] = standardizer(teacher_matrix(s, teacher_keys)).astype(np.float16)
            if label_source == "image":
                self.labels[i] = np.full(n, s["y"], dtype=np.int64)
            elif label_source == "node":
                self.labels[i] = np.asarray(s["node_y"], dtype=np.int64)
            else:
                self.labels[i] = np.full(n, -1, dtype=np.int64)
            for j, c in enumerate(s["tan_crops"]):
                self.items.append((i, j))
                self.sizes.append(c.shape[0] * c.shape[1])
                self.dims.append((c.shape[0], c.shape[1]))
        self.target_dim = standardizer.dim if teacher_keys else 1

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        i, j = self.items[idx]
        s = self.samples[i]
        img = s["tan_crops"][j].astype(np.float32) / 255.0
        m = s["tan_masks"][j].astype(np.float32)
        if self.augment == "full":
            img, m = train_aug(img, m)
        elif self.augment == "geometric":
            img, m = geometric_aug(img, m)
        target = (torch.from_numpy(self.targets[i][j].astype(np.float32)) if self.targets
                  else torch.zeros(1))
        label = int(self.labels[i][j])
        if self.student == "resnet18":
            img = fixed_crop(img, m, self.crop_size, self.fill_mode)
            second = torch.zeros(1)
        elif self.masked:
            second = torch.from_numpy(np.ascontiguousarray(m))
        else:
            img, colour = fill_outside(img, m, self.fill_mode)
            second = torch.from_numpy(colour)
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return img, second, target, label

class BudgetBatchSampler(torch.utils.data.Sampler):

    def __init__(self, dataset, batch_size, max_pixels, shuffle=True):
        order = sorted(range(len(dataset)), key=lambda i: dataset.sizes[i])
        self.batches, cur, side = [], [], 0
        for i in order:
            s = max(dataset.dims[i])
            new_side = max(side, s)
            if cur and (len(cur) >= batch_size or (len(cur) + 1) * new_side * new_side > max_pixels):
                self.batches.append(cur)
                cur, new_side = [], s
            cur.append(i)
            side = new_side
        if cur:
            self.batches.append(cur)
        self.shuffle = shuffle

    def __iter__(self):
        batches = list(self.batches)
        if self.shuffle:
            random.shuffle(batches)
        yield from batches

    def __len__(self):
        return len(self.batches)

def make_size_sampler(ds, batch_size, shuffle, max_pixels=0):
    if max_pixels:
        return BudgetBatchSampler(ds, batch_size, max_pixels, shuffle=shuffle)
    return SizeBatchSampler(ds, batch_size, shuffle=shuffle)

def collate_masked(batch):
    imgs, masks, targets, labels = zip(*batch)
    H = max(im.shape[1] for im in imgs)
    W = max(im.shape[2] for im in imgs)
    imgs_p = torch.stack([F.pad(im, (0, W - im.shape[2], 0, H - im.shape[1])) for im in imgs])
    masks_p = torch.stack([F.pad(m, (0, W - m.shape[1], 0, H - m.shape[0])) for m in masks])
    return imgs_p, masks_p, torch.stack(targets), torch.as_tensor(labels, dtype=torch.long)

def collate_filled(batch):
    imgs, colours, targets, labels = zip(*batch)
    H = max(im.shape[1] for im in imgs)
    W = max(im.shape[2] for im in imgs)
    canvases = []
    for im, c in zip(imgs, colours):
        canvas = c.view(3, 1, 1).expand(3, H, W).clone()
        canvas[:, :im.shape[1], :im.shape[2]] = im
        canvases.append(canvas)
    return torch.stack(canvases), None, torch.stack(targets), torch.as_tensor(labels, dtype=torch.long)

def collate_fixed(batch):
    imgs, _, targets, labels = zip(*batch)
    return torch.stack(imgs), None, torch.stack(targets), torch.as_tensor(labels, dtype=torch.long)

class Projector(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)

def _class_weights(ds, num_classes, device):
    labels = np.concatenate([ds.labels[i] for i in ds.labels])
    labels = labels[labels >= 0]
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = np.ones(num_classes)
    present = counts > 0
    w[present] = counts.sum() / (present.sum() * counts[present])
    return torch.tensor(w, dtype=torch.float32, device=device), counts

def _losses(student, projector, imgs, masks, targets, labels, w_distill, w_ce, class_weights, reduction="mean"):
    logits, emb = student(imgs, masks) if masks is not None else student(imgs)
    total = torch.zeros((), device=imgs.device)
    parts = {}
    if w_distill > 0:
        p = projector(emb)
        cos = 1.0 - F.cosine_similarity(p, targets, dim=1)
        mse = ((p - targets) ** 2).mean(dim=1)
        ld = cos + mse
        ld = ld.mean() if reduction == "mean" else ld.sum()
        total = total + w_distill * ld
        parts["distill"] = ld.item()
    if w_ce > 0:
        valid = labels >= 0
        if valid.any():
            lc = F.cross_entropy(logits[valid], labels[valid], weight=class_weights,
                                 reduction="mean" if reduction == "mean" else "sum")
            total = total + w_ce * lc
            parts["ce"] = lc.item()
    return total, parts

def train_tan_distill(samples, train_idx, val_idx, device, *, num_classes, teacher_keys,
                      w_distill=1.0, w_ce=0.0, label_source=None, masked=True, fill_mode="mean",
                      student=None, crop_size=128, max_batch_pixels=0,
                      epochs=75, patience=15, batch_size=16, lr=1e-4, weight_decay=1e-3,
                      augment="full", class_balance=False, num_workers=4, verbose=True):
    if w_distill > 0 and not teacher_keys:
        raise ValueError("w_distill > 0 needs at least one teacher key")
    if w_ce > 0 and label_source not in ("image", "node"):
        raise ValueError("w_ce > 0 needs label_source 'image' or 'node'")
    kind = student or ("tan" if masked else "tanunmasked")
    if kind not in STUDENTS:
        raise ValueError(f"student must be one of {STUDENTS}")
    std = TargetStandardizer(samples, train_idx, teacher_keys) if w_distill > 0 else None
    keys = teacher_keys if w_distill > 0 else []
    train_ds = DistillCropDataset(samples, train_idx, keys, std, label_source if w_ce > 0 else None,
                                  augment=augment, fill_mode=fill_mode, student=kind, crop_size=crop_size)
    val_ds = DistillCropDataset(samples, val_idx, keys, std, label_source if w_ce > 0 else None,
                                augment="none", fill_mode=fill_mode, student=kind, crop_size=crop_size)
    collate = {"tan": collate_masked, "tanunmasked": collate_filled, "resnet18": collate_fixed}[kind]
    loader_kw = dict(collate_fn=collate, pin_memory=True)
    if num_workers > 0:
        loader_kw.update(num_workers=num_workers, persistent_workers=True)
    val_kw = {**loader_kw, "num_workers": min(2, num_workers)} if num_workers > 0 else loader_kw
    if kind == "resnet18":
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kw)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **val_kw)
    else:
        train_loader = DataLoader(train_ds, batch_sampler=make_size_sampler(train_ds, batch_size, True, max_batch_pixels),
                                  **loader_kw)
        val_loader = DataLoader(val_ds, batch_sampler=make_size_sampler(val_ds, batch_size, False, max_batch_pixels),
                                **val_kw)

    class_weights = None
    if w_ce > 0 and class_balance:
        class_weights, counts = _class_weights(train_ds, num_classes, device)
        if verbose:
            print(f"  class-balanced CE: counts {counts.astype(int).tolist()} -> "
                  f"weights {np.round(class_weights.cpu().numpy(), 2).tolist()}")

    model = {"tan": TissueAwareNetwork, "tanunmasked": TANUnmasked,
             "resnet18": ScratchCNN}[kind](num_classes).to(device)
    projector = Projector(model.embedding_dim, std.dim).to(device) if w_distill > 0 else nn.Identity()
    params = list(model.parameters()) + list(projector.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if verbose:
        name = {"tan": "TAN", "tanunmasked": f"TAN-unmasked ({fill_mode})",
                "resnet18": f"ResNet18 ({crop_size}px, {fill_mode} fill)"}[kind]
        print(f"  {name} student: {len(train_ds)} train / "
              f"{len(val_ds)} val superpixels, teachers={keys}, w_distill={w_distill}, w_ce={w_ce} "
              f"({label_source}), augment={augment}")

    best, best_state, bad, epoch = math.inf, None, 0, 0
    for epoch in range(epochs):
        t_epoch = time.time()
        model.train(); projector.train()
        run, nb = 0.0, 0
        for imgs, masks, targets, labels in train_loader:
            imgs, targets, labels = imgs.to(device), targets.to(device), labels.to(device)
            masks = masks.to(device) if masks is not None else None
            opt.zero_grad()
            loss, _ = _losses(model, projector, imgs, masks, targets, labels, w_distill, w_ce, class_weights)
            if not loss.requires_grad:
                continue
            loss.backward()
            opt.step()
            run += loss.item(); nb += 1
        sched.step()

        model.eval(); projector.eval()
        vsum, vparts, n = 0.0, {}, 0
        with torch.no_grad():
            for imgs, masks, targets, labels in val_loader:
                imgs, targets, labels = imgs.to(device), targets.to(device), labels.to(device)
                masks = masks.to(device) if masks is not None else None
                loss, parts = _losses(model, projector, imgs, masks, targets, labels,
                                      w_distill, w_ce, class_weights)
                vsum += loss.item() * imgs.shape[0]; n += imgs.shape[0]
                for k, v in parts.items():
                    vparts[k] = vparts.get(k, 0.0) + v * imgs.shape[0]
        vloss = vsum / max(n, 1)
        pstr = " ".join(f"{k}={v / max(n, 1):.4f}" for k, v in vparts.items())
        print(f"  [epoch {epoch + 1}/{epochs}] train={run / max(nb, 1):.4f} val={vloss:.4f} ({pstr}) "
              f"{time.time() - t_epoch:.0f}s", flush=True)
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = ({k: v.detach().clone() for k, v in model.state_dict().items()},
                          {k: v.detach().clone() for k, v in projector.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stopping at epoch {epoch + 1}")
                break
    if best_state is not None:
        model.load_state_dict(best_state[0])
        projector.load_state_dict(best_state[1])
    model.eval()
    for dl in (train_loader, val_loader):
        it = getattr(dl, "_iterator", None)
        if it is not None and hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()
    del train_loader, val_loader, train_ds, val_ds, best_state
    gc.collect()
    return model, {"best_val_loss": best, "epochs_run": epoch + 1, "projector": projector,
                     "standardizer": std}

def extract_student_embeddings(student, sample, device, masked=True, fill_mode="mean", kind=None,
                               crop_size=128, batch_size=256):
    kind = kind or ("tan" if masked else "tanunmasked")
    if kind == "tan":
        from train_tan_extractor import extract_embeddings_for_sample
        return extract_embeddings_for_sample(student, sample, device)
    if kind == "tanunmasked":
        from tan_unmasked import extract_embeddings_for_sample
        return extract_embeddings_for_sample(student, sample, device, fill_mode=fill_mode)
    crops, masks = sample["tan_crops"], sample["tan_masks"]
    embs = np.zeros((len(crops), student.embedding_dim), dtype=np.float32)
    student.eval()
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            batch = [fixed_crop(c.astype(np.float32) / 255.0, m.astype(np.float32), crop_size, fill_mode)
                     for c, m in zip(crops[start:start + batch_size], masks[start:start + batch_size])]
            x = torch.from_numpy(np.ascontiguousarray(np.stack(batch).transpose(0, 3, 1, 2))).to(device)
            embs[start:start + len(batch)] = student(x)[1].cpu().numpy()
    return embs
