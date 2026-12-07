"""Predict the held-out test set with the 4 cross-validation U-Nets.

For every test image:
  * each fold model predicts class probabilities (averaged with a horizontal-flip copy);
  * the four probability maps are averaged (ensemble) and the arg-max gives the label map.

Outputs (in --out, default runs/unet/test):
    pred/<name>.png            ensemble label map (0 background, 1 breech face, 2 firing pin)
    prob/<name>.npz            ensemble probabilities of breech face and firing pin (float16)
    fold<k>/pred/<name>.png    label map of each single fold model (to report mean +/- std)

Usage:
    python src/predict_unet.py --runs runs/unet --out runs/unet/test
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_unet import build_model, to_tensor  # noqa: E402


def load(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["encoder"], ck.get("dropout", 0.0), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def predict_probs(model, img, device):
    x = to_tensor(img)[None].to(device)
    p = model(x).softmax(1)
    p = p + model(x.flip(-1)).softmax(1).flip(-1)          # flip test-time augmentation
    return (p / 2)[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--runs", default="runs/unet")
    ap.add_argument("--out", default="runs/unet/test")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpts = sorted(glob.glob(os.path.join(a.runs, "fold*", "best.pt")))
    models = [load(c, device) for c in ckpts]
    print(f"{len(models)} fold models: {[os.path.basename(os.path.dirname(c)) for c in ckpts]}")

    with open(os.path.join(a.data, "splits.csv")) as f:
        names = [r["name"] for r in csv.DictReader(f) if r["split"] == a.split]
    for sub in ["pred", "prob"] + [f"fold{k}/pred" for k in range(len(models))]:
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)

    for n in names:
        img = cv2.imread(os.path.join(a.data, "images", f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        probs = []
        for k, m in enumerate(models):
            p = predict_probs(m, img, device)
            probs.append(p)
            cv2.imwrite(os.path.join(a.out, f"fold{k}", "pred", f"{n}.png"), p.argmax(0).astype(np.uint8))
        p = np.mean(probs, 0)
        cv2.imwrite(os.path.join(a.out, "pred", f"{n}.png"), p.argmax(0).astype(np.uint8))
        np.savez_compressed(os.path.join(a.out, "prob", f"{n}.npz"), p[1:].astype(np.float16))
    print(f"predicted {len(names)} {a.split} images -> {a.out}")


if __name__ == "__main__":
    main()
