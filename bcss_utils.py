import csv
import re
from pathlib import Path

BCSS_CODES = {
    0: "outside_roi", 1: "tumor", 2: "stroma", 3: "lymphocytic_infiltrate",
    4: "necrosis_or_debris", 5: "glandular_secretions", 6: "blood", 7: "exclude",
    8: "metaplasia_NOS", 9: "fat", 10: "plasma_cells", 11: "other_immune_infiltrate",
    12: "mucoid_material", 13: "normal_acinus_or_duct", 14: "lymphatics",
    15: "undetermined", 16: "nerve", 17: "skin_adnexa", 18: "blood_vessel",
    19: "angioinvasion", 20: "dcis", 21: "other",
}

CLASS_NAMES = ["tumor", "stroma", "inflammatory", "necrosis", "other"]
CODE_TO_CLASS = {
    0: None, 7: None, 15: None,
    1: 0, 19: 0, 20: 0,
    2: 1,
    3: 2, 10: 2, 11: 2,
    4: 3,
    5: 4, 6: 4, 8: 4, 9: 4, 12: 4, 13: 4, 14: 4,
    16: 4, 17: 4, 18: 4, 21: 4,
}
IGNORE = 255

TEST_SITES = {"OL", "LL", "E2", "EW", "GM", "S3"}
VAL_SITES = {"BH", "C8", "A8", "A1", "E9"}

IMAGE_EXTENSIONS = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}

def code_lut(max_code=255):
    import numpy as np
    lut = np.full(max_code + 1, IGNORE, dtype=np.uint8)
    for code, cls in CODE_TO_CLASS.items():
        if cls is not None:
            lut[code] = cls
    return lut

def check_codes_tsv(path):
    found = {}
    with open(path, newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 2:
                continue
            try:
                found[int(row[1])] = row[0].strip()
            except ValueError:
                continue
    bad = {c: (n, BCSS_CODES.get(c)) for c, n in found.items() if BCSS_CODES.get(c) != n}
    if bad:
        raise ValueError(f"gtruth_codes.tsv disagrees with bcss_utils.BCSS_CODES: {bad}. "
                         f"Update BCSS_CODES/CODE_TO_CLASS before building.")
    return found

def site_of(name):
    m = re.search(r"TCGA-([A-Z0-9]{2})-", name)
    if not m:
        raise ValueError(f"cannot read the TCGA site code from {name!r}")
    return m.group(1)

def split_of(name):
    site = site_of(name)
    if site in TEST_SITES:
        return "test"
    if site in VAL_SITES:
        return "val"
    return "train"

def _candidates(root, keywords):
    out = []
    for d in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        if any(k in d.name.lower() for k in keywords):
            if any(p.suffix.lower() in IMAGE_EXTENSIONS for p in d.iterdir() if p.is_file()):
                out.append(d)
    return out

def find_pairs(root, images_dir=None, masks_dir=None):
    root = Path(root)
    if images_dir is None:
        c = [d for d in _candidates(root, ["rgb", "image"]) if "mask" not in d.name.lower()]
        if len(c) != 1:
            raise FileNotFoundError(f"could not identify the image folder under {root} "
                                    f"(candidates: {[str(x) for x in c]}); pass --images-dir")
        images_dir = c[0]
    if masks_dir is None:
        c = _candidates(root, ["mask", "gt"])
        if len(c) != 1:
            raise FileNotFoundError(f"could not identify the mask folder under {root} "
                                    f"(candidates: {[str(x) for x in c]}); pass --masks-dir")
        masks_dir = c[0]
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    masks = {p.stem: p for p in masks_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    pairs, missing = [], []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if p.stem in masks:
            pairs.append((p, masks[p.stem]))
        else:
            missing.append(p.name)
    if missing:
        print(f"[warn] {len(missing)} image(s) without a mask, skipped: {missing[:5]}")
    return pairs, images_dir, masks_dir
