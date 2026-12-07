"""Pair NIST cartridge-case photos with the Dundee hand-drawn masks, cache them at 512x512 and
make a reproducible, leakage-free split.

Output (in --out, default data/prepared):
    images/<name>.png   8-bit grayscale photo resized to 512x512
    labels/<name>.png   label map: 0 = background, 1 = breech face, 2 = firing pin
    splits.csv          name, study, case, dundee_split, split ('test' or 'cv'), fold (0..K-1, -1 for test)

Why a new split: each cartridge case was photographed twice (two lightings, R and S). The
official Dundee split puts the two photos of 374 of its ~895 cases into different splits, so a
test photo's twin can be in training. Here both photos of a case always land in the same part:
about 15% of cases are held out as the test set and the rest are divided into K folds for
cross-validation. A case's part is a hash of (seed, case name), so the split is identical on
every run and does not change as more images are downloaded.

The Dundee masks are 512x512 and were drawn on the photos resized to that size, so the photo is
resized the same way (no cropping) to keep them aligned.

Usage:
    python src/prepare_data.py --nist data/nist/images --dundee data/dundee --out data/prepared
"""
import argparse
import csv
import glob
import os
import hashlib
import re

import cv2
import numpy as np

MASK_RE = re.compile(r"(Train|Validate|Test)_Mask_Face-(BreechFace|FiringPin)_ImageName-(.*)\.png$")
SIZE = 512


def norm(name: str) -> str:
    """Dundee writes 'Fadul-1-1-BF-R' for the NIST file 'Fadul 1-1 BF R.png'."""
    return re.sub(r"[\s_\-]+", "-", os.path.splitext(os.path.basename(name))[0].lower())


def case_key(name: str) -> str:
    """Physical cartridge case = image name with the lighting tag (R / S) removed."""
    n = name
    n = re.sub(r"_BF[RS]$", "", n)                    # FBI-13926-FS1_BFR, HCIFS-..._BFS
    n = re.sub(r"-BF-[RS]$", "", n)                   # Fadul-1-1-BF-R, SS007_CCI-BF-S
    n = re.sub(r"^(CW|TW)[RS]BF", r"\1BF", n)         # CWRBF0001 / CWSBF0001
    n = re.sub(r"^NBIDE-[RS]-", "NBIDE-", n)          # NBIDE-R-BF-001 / NBIDE-S-BF-001
    return n


def assign_splits(rows, test_frac, folds, seed):
    """Each case gets its part from a hash of (seed, case name) alone, so the assignment is
    reproducible and does not change when more images are added later."""
    for r in rows:
        h = int(hashlib.sha256(f"{seed}:{r['case']}".encode()).hexdigest(), 16)
        u = (h % 10**8) / 10**8                         # uniform in [0, 1)
        r["split"], r["fold"] = ("test", -1) if u < test_frac else ("cv", (h // 10**8) % folds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nist", default="data/nist/images")
    ap.add_argument("--dundee", default="data/dundee")
    ap.add_argument("--out", default="data/prepared")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    photos = {norm(p): p for p in glob.glob(os.path.join(a.nist, "*", "*.png"))}
    masks = {}
    for p in glob.glob(os.path.join(a.dundee, "*", "*", "*.png")):
        m = MASK_RE.search(os.path.basename(p))
        if m:
            masks.setdefault(m.group(3), {"dundee_split": m.group(1)})[m.group(2)] = p

    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    rows, missing = [], 0
    for name, mk in sorted(masks.items()):
        photo = photos.get(norm(name))
        if photo is None or "BreechFace" not in mk or "FiringPin" not in mk:
            missing += 1
            continue
        img_out = os.path.join(a.out, "images", f"{name}.png")
        lbl_out = os.path.join(a.out, "labels", f"{name}.png")
        if not (os.path.exists(img_out) and os.path.exists(lbl_out)):   # cached from a previous run
            img = cv2.imread(photo, cv2.IMREAD_GRAYSCALE)
            if img is None:
                missing += 1
                continue
            lbl = np.zeros((SIZE, SIZE), np.uint8)
            lbl[cv2.imread(mk["BreechFace"], cv2.IMREAD_GRAYSCALE) > 127] = 1
            lbl[cv2.imread(mk["FiringPin"], cv2.IMREAD_GRAYSCALE) > 127] = 2
            cv2.imwrite(img_out, cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
            cv2.imwrite(lbl_out, lbl)
        rows.append({"name": name, "study": os.path.basename(os.path.dirname(photo)),
                     "case": case_key(name), "dundee_split": mk["dundee_split"]})

    assign_splits(rows, a.test_frac, a.folds, a.seed)
    with open(os.path.join(a.out, "splits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "study", "case", "dundee_split", "split", "fold"])
        w.writeheader()
        w.writerows(rows)

    n_test = sum(r["split"] == "test" for r in rows)
    per_fold = [sum(r["fold"] == k for r in rows) for k in range(a.folds)]
    print(f"{len(rows)} images ({len({r['case'] for r in rows})} cases): test {n_test}, folds {per_fold}; "
          f"{missing} masks without a downloaded photo yet")


if __name__ == "__main__":
    main()
