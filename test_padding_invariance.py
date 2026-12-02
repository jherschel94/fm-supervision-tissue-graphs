import numpy as np
import torch
import torch.nn.functional as F

from tissue_aware_network import TissueAwareNetwork

def make_crop(rng, h, w):
    x = torch.from_numpy(rng.random((1, 3, h, w), dtype=np.float32))
    yy, xx = np.mgrid[:h, :w]
    mask = (((yy - h / 2) / (h / 2.2)) ** 2 + ((xx - w / 2) / (w / 2.2)) ** 2 < 1.0).astype(np.float32)
    return x, torch.from_numpy(mask)[None]

@torch.no_grad()
def embed(model, x, mask, pad_h=0, pad_w=0):
    if pad_h or pad_w:
        x, mask = F.pad(x, (0, pad_w, 0, pad_h)), F.pad(mask, (0, pad_w, 0, pad_h))
    _, e = model(x, mask)
    return e[0].numpy()

def run(align_to, n=40, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TissueAwareNetwork(num_classes=4, align_to=align_to).eval()
    rels = []
    for _ in range(n):
        h, w = int(rng.integers(40, 160)), int(rng.integers(40, 160))
        x, m = make_crop(rng, h, w)
        a = embed(model, x, m)
        b = embed(model, x, m, int(rng.integers(1, 40)), int(rng.integers(1, 40)))
        rels.append(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))
    rels = np.array(rels)
    print(f"align_to={str(align_to):>4}: relative L2 difference alone vs. padded batch -> "
          f"median {np.median(rels):.2e}, max {rels.max():.2e}")
    return rels

if __name__ == "__main__":
    v1 = run(None)
    v2 = run(16)
    assert v2.max() < 1e-5, "v2: embeddings still depend on batch padding"
    print("OK: with align_to=16 the embedding does not depend on batch padding "
          f"(v1 would differ by up to {v1.max():.1%}).")
