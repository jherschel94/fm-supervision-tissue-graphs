import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from train_gnn_kfold import GNNBackbone

class MLPBackbone(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, num_layers=3, dropout=0.3):
        super().__init__()
        dims = [in_channels] + [hidden_channels] * num_layers
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.bns = nn.ModuleList(nn.BatchNorm1d(hidden_channels) for _ in range(num_layers))
        self.dropout = dropout

    def forward(self, x, edge_index=None):
        for lin, bn in zip(self.lins, self.bns):
            x = F.dropout(F.relu(bn(lin(x))), p=self.dropout, training=self.training)
        return x

class NodeGNN(nn.Module):
    def __init__(self, in_channels, num_classes, hidden_channels=64, num_layers=3, dropout=0.3,
                 conv_type="gat"):
        super().__init__()
        self.backbone = (MLPBackbone(in_channels, hidden_channels, num_layers, dropout)
                         if conv_type == "mlp" else
                         GNNBackbone(in_channels, hidden_channels, num_layers, dropout, conv_type))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_channels, num_classes))

    def forward(self, x, edge_index):
        return self.head(self.backbone(x, edge_index))

def fit_scaler(samples, indices, key):
    scaler = StandardScaler()
    for i in indices:
        scaler.partial_fit(np.asarray(samples[i][key], dtype=np.float32))
    return scaler

def make_node_data(sample, scaler, key):
    x = scaler.transform(np.asarray(sample[key], dtype=np.float32)).astype(np.float32)
    return Data(x=torch.from_numpy(x),
                edge_index=torch.as_tensor(sample["edge_index"], dtype=torch.long),
                y=torch.as_tensor(sample["node_y"], dtype=torch.long))

def train_node_gnn(samples, train_idx, val_idx, num_classes, device, *, key="cnn_embedding",
                   conv_type="gat", hidden_channels=64, num_layers=3, dropout=0.3, lr=1e-3,
                   epochs=100, patience=15, batch_size=4, class_balance=False):
    scaler = fit_scaler(samples, train_idx, key)
    train_data = [make_node_data(samples[i], scaler, key) for i in train_idx]
    val_data = [make_node_data(samples[i], scaler, key) for i in val_idx]
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size)

    weight = None
    if class_balance:
        y = torch.cat([d.y for d in train_data])
        y = y[y >= 0]
        counts = torch.bincount(y, minlength=num_classes).double()
        w = torch.ones(num_classes, dtype=torch.double)
        present = counts > 0
        w[present] = counts.sum() / (present.sum() * counts[present])
        weight = w.float().to(device)

    model = NodeGNN(train_data[0].x.shape[1], num_classes, hidden_channels, num_layers, dropout,
                    conv_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad, epoch = math.inf, None, 0, 0
    for epoch in range(epochs):
        model.train()
        for b in train_loader:
            b = b.to(device)
            if not bool((b.y >= 0).any()):
                continue
            opt.zero_grad()
            loss = F.cross_entropy(model(b.x, b.edge_index), b.y, weight=weight, ignore_index=-1)
            loss.backward()
            opt.step()
        model.eval()
        vsum, n = 0.0, 0
        with torch.no_grad():
            for b in val_loader:
                b = b.to(device)
                nv = int((b.y >= 0).sum())
                if nv == 0:
                    continue
                vsum += F.cross_entropy(model(b.x, b.edge_index), b.y, weight=weight,
                                        ignore_index=-1, reduction="sum").item()
                n += nv
        vloss = vsum / max(n, 1)
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler, epoch + 1

def evaluate_node_gnn(model, scaler, samples, indices, num_classes, device, key="cnn_embedding"):
    trues, preds = [], []
    pix_cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for i in indices:
            s = samples[i]
            d = make_node_data(s, scaler, key).to(device)
            pred = model(d.x, d.edge_index).argmax(1).cpu().numpy()
            y = np.asarray(s["node_y"])
            lab = y >= 0
            trues.append(y[lab]); preds.append(pred[lab])
            hist = np.asarray(s["node_hist"], dtype=np.int64)
            onehot = np.eye(num_classes, dtype=np.int64)[pred]
            pix_cm += hist.T @ onehot
    return node_and_pixel_metrics(np.concatenate(trues), np.concatenate(preds), pix_cm, num_classes)

def node_and_pixel_metrics(trues, preds, pix_cm, num_classes):
    labels = list(range(num_classes))
    tp = np.diag(pix_cm).astype(np.float64)
    fp = pix_cm.sum(0) - tp
    fn = pix_cm.sum(1) - tp
    present = pix_cm.sum(1) > 0
    dice = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    return {
        "node_accuracy": float(accuracy_score(trues, preds)),
        "node_macro_f1": float(f1_score(trues, preds, labels=labels, average="macro", zero_division=0)),
        "node_f1_per_class": f1_score(trues, preds, labels=labels, average=None, zero_division=0).tolist(),
        "node_confusion_matrix": confusion_matrix(trues, preds, labels=labels).tolist(),
        "pixel_accuracy": float(tp.sum() / max(pix_cm.sum(), 1)),
        "pixel_macro_dice": float(np.nanmean(dice[present])),
        "pixel_dice_per_class": [None if np.isnan(v) else float(v) for v in dice],
        "pixel_confusion_matrix": pix_cm.tolist(),
        "n_test_nodes": int(len(trues)),
    }
