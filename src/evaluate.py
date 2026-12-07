"""Score a folder of predicted label maps against the ground truth (method-agnostic).

Predictions and ground truth are 512x512 PNG label maps: 0 = background, 1 = breech face,
2 = firing pin. Ground truth is data/prepared/labels/<name>.png; the image names of a split
come from data/prepared/splits.csv (column 'split', e.g. 'test' or 'cv'; 'all' = no filter).
Only images of the split present in both folders are scored.

For each class two kinds of score are reported:
    micro: Dice / IoU from pixel counts summed over all images
    mean:  Dice / IoU computed per image, then averaged; std over images is also reported (an image where the class is absent
           from both prediction and truth counts as 1.0)

Usage:
    python src/evaluate.py --pred runs/sam2_segmind/test/pred --split test \
        --out runs/sam2_segmind/metrics.json
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = {1: "breech_face", 2: "firing_pin"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="folder of predicted <name>.png label maps")
    ap.add_argument("--split", default="test", help="split in splits.csv ('test', 'cv' or 'all')")
    ap.add_argument("--gt", default=os.path.join(ROOT, "data", "prepared", "labels"),
                    help="ground-truth label folder")
    ap.add_argument("--splits", default=os.path.join(ROOT, "data", "prepared", "splits.csv"))
    ap.add_argument("--out", default=None, help="write metrics JSON here")
    a = ap.parse_args()

    with open(a.splits) as f:
        wanted = {r["name"] for r in csv.DictReader(f) if a.split == "all" or r["split"] == a.split}
    pred = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(a.pred, "*.png"))}
    gt = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(a.gt, "*.png"))}
    names = sorted(pred.keys() & gt.keys() & wanted)
    if not names:
        raise SystemExit(f"No common images between {a.pred} and {a.gt}")

    sums = {c: np.zeros(3) for c in CLASSES}  # intersection, pred area, gt area
    per_image = {}
    for n in names:
        p = cv2.imread(pred[n], cv2.IMREAD_GRAYSCALE)
        t = cv2.imread(gt[n], cv2.IMREAD_GRAYSCALE)
        if p.shape != t.shape:
            p = cv2.resize(p, t.shape[::-1], interpolation=cv2.INTER_NEAREST)
        per_image[n] = {}
        for c, cname in CLASSES.items():
            pc, tc = p == c, t == c
            i, ps, ts = float((pc & tc).sum()), float(pc.sum()), float(tc.sum())
            sums[c] += (i, ps, ts)
            dice = 2 * i / (ps + ts) if ps + ts else 1.0
            iou = i / (ps + ts - i) if ps + ts else 1.0
            per_image[n][cname] = {"dice": dice, "iou": iou}

    summary = {}
    for c, cname in CLASSES.items():
        i, ps, ts = sums[c]
        summary[cname] = {
            "dice_micro": 2 * i / (ps + ts) if ps + ts else 1.0,
            "iou_micro": i / (ps + ts - i) if ps + ts else 1.0,
            "dice_mean": float(np.mean([per_image[n][cname]["dice"] for n in names])),
            "iou_mean": float(np.mean([per_image[n][cname]["iou"] for n in names])),
            "dice_std": float(np.std([per_image[n][cname]["dice"] for n in names])),
            "iou_std": float(np.std([per_image[n][cname]["iou"] for n in names])),
        }

    print(f"{len(names)} images of split '{a.split}' ({len(wanted)} listed)  pred: {a.pred}")
    print(f"{'class':<12} {'Dice micro':>10} {'IoU micro':>10} {'Dice mean +- std':>18} {'IoU mean +- std':>18}")
    for cname, s in summary.items():
        print(f"{cname:<12} {s['dice_micro']:>10.4f} {s['iou_micro']:>10.4f} "
              f"{s['dice_mean']:>9.4f} +- {s['dice_std']:.4f} {s['iou_mean']:>9.4f} +- {s['iou_std']:.4f}")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"pred": a.pred, "gt": a.gt, "split": a.split, "n_images": len(names),
                       "summary": summary, "per_image": per_image}, f, indent=1)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
