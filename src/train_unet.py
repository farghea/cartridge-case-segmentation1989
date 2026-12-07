"""Train a U-Net (ResNet-34 encoder, ImageNet weights) to segment breech face and firing pin.

Classes: 0 = background, 1 = breech face, 2 = firing pin.
Loss: cross-entropy + Dice.
Augmentation: mirror, full rotation, zoom, stretch, shear, shift (geometric, applied to photo
and label) and brightness/contrast/gamma jitter, CLAHE, blur and noise (photometric, photo only).

Data: data/prepared from prepare_data.py (15% test held out, rest in 4 grouped CV folds).

Usage:
    python src/train_unet.py --fold 0 --out runs/unet/fold0 --epochs 40
    python src/train_unet.py --fold 0 --out runs/unet/fold0 --epochs 40 --resume   # continue
"""
import argparse
import csv
import json
import math
import os
import random
import time

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CLASSES = ["background", "breech_face", "firing_pin"]


def read_splits(root):
    with open(os.path.join(root, "splits.csv")) as f:
        return list(csv.DictReader(f))


def fold_names(root, fold):
    """Cross-validation fold k: train on the other CV folds, validate on fold k. Test is never used."""
    rows = read_splits(root)
    train = [r["name"] for r in rows if r["split"] == "cv" and int(r["fold"]) != fold]
    val = [r["name"] for r in rows if r["split"] == "cv" and int(r["fold"]) == fold]
    return train, val


def to_tensor(img):
    """Grayscale uint8 -> 3-channel float tensor normalised like the ImageNet encoder expects."""
    return torch.from_numpy(img).float().div(255).sub(0.45).div(0.225)[None].repeat(3, 1, 1)


class CartridgeDataset(Dataset):
    def __init__(self, root, names, augment=False):
        self.root, self.names, self.augment = root, names, augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        img = cv2.imread(os.path.join(self.root, "images", f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        lbl = cv2.imread(os.path.join(self.root, "labels", f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        if self.augment:
            img, lbl = augment(img, lbl)
        return to_tensor(img), torch.from_numpy(lbl.astype(np.int64))


def build_model(encoder="resnet34", dropout=0.0, pretrained=True):
    """U-Net with an ImageNet-pretrained encoder. Optional spatial dropout on the decoder output,
    just before the final 1x1 classification layer."""
    model = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                     in_channels=3, classes=len(CLASSES))
    if dropout > 0:
        model.segmentation_head = torch.nn.Sequential(torch.nn.Dropout2d(dropout), model.segmentation_head)
    return model


def random_affine(h, w):
    """One 2x3 matrix combining rotation, zoom, stretch (different x/y scale), shear and shift."""
    ang = math.radians(random.uniform(-180, 180))       # a cartridge head has no preferred orientation
    zoom = random.uniform(0.85, 1.15)
    sx, sy = zoom * random.uniform(0.92, 1.08), zoom * random.uniform(0.92, 1.08)  # stretch
    shx, shy = random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1)                # shear
    tx, ty = random.uniform(-0.05, 0.05) * w, random.uniform(-0.05, 0.05) * h        # shift
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    A = R @ np.array([[1, shx], [shy, 1]]) @ np.diag([sx, sy])
    c = np.array([w / 2, h / 2])
    return np.hstack([A, (c - A @ c + [tx, ty])[:, None]])


def augment(img, lbl):
    """Geometric transforms are applied to photo and label alike; photometric ones to the photo only."""
    h, w = img.shape
    if random.random() < 0.5:                            # mirror
        img, lbl = img[:, ::-1], lbl[:, ::-1]
    if random.random() < 0.8:                            # rotation + zoom + stretch + shear + shift
        M = random_affine(h, w)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        lbl = cv2.warpAffine(np.ascontiguousarray(lbl), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)

    if random.random() < 0.2:                                              # local contrast (lighting R vs S)
        img = cv2.createCLAHE(clipLimit=random.uniform(1.5, 3.0), tileGridSize=(8, 8)).apply(np.ascontiguousarray(img))
    img = img.astype(np.float32)
    img = img * random.uniform(0.75, 1.25) + random.uniform(-25, 25)       # contrast / brightness jitter
    if random.random() < 0.3:                                              # gamma (lighting response)
        img = 255 * (np.clip(img, 0, 255) / 255) ** random.uniform(0.7, 1.5)
    if random.random() < 0.2:                                              # slight defocus
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
    if random.random() < 0.2:                                              # sensor noise
        img = img + np.random.normal(0, random.uniform(2, 8), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), np.ascontiguousarray(lbl)


def dice_loss(logits, target, eps=1.0):
    p = logits.softmax(1)
    t = F.one_hot(target, p.shape[1]).permute(0, 3, 1, 2).float()
    inter = (p * t).sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + eps))[1:].mean()


@torch.no_grad()
def scores(pred, target, n_cls=3):
    """Per-class Dice and IoU summed over the batch (returns intersection, pred area, target area)."""
    out = []
    for c in range(1, n_cls):
        p, t = pred == c, target == c
        out.append(((p & t).sum().item(), p.sum().item(), t.sum().item()))
    return out


def evaluate(model, loader, device):
    model.eval()
    acc = np.zeros((2, 3))
    with torch.no_grad(), torch.autocast("cuda", enabled=device == "cuda"):
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            acc += np.array(scores(pred, y))
    inter, ps, ts = acc[:, 0], acc[:, 1], acc[:, 2]
    dice = 2 * inter / (ps + ts)
    iou = inter / (ps + ts - inter)
    return {f"dice_{c}": d for c, d in zip(CLASSES[1:], dice)} | {f"iou_{c}": i for c, i in zip(CLASSES[1:], iou)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--fold", type=int, default=0, help="cross-validation fold used for validation")
    ap.add_argument("--out", default="runs/unet/fold0")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    train_names, val_names = fold_names(a.data, a.fold)
    train = CartridgeDataset(a.data, train_names, augment=True)
    val = CartridgeDataset(a.data, val_names)
    print(f"fold {a.fold}: train {len(train)}  val {len(val)}  device {device}  seed {a.seed}")
    tl = DataLoader(train, a.batch, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    vl = DataLoader(val, a.batch, num_workers=4)

    model = build_model(a.encoder, a.dropout, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    # Resume: last.pt holds everything needed to continue exactly where training stopped.
    best, history, start = -1, [], 1
    last_path = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        best, history, start = ck["best"], ck["history"], ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']} (best mean val Dice {best:.4f})")

    for ep in range(start, a.epochs + 1):
        model.train(); t0 = time.time(); total = 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits, y) + dice_loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            total += loss.item()
        m = evaluate(model, vl, device)
        mean_dice = (m["dice_breech_face"] + m["dice_firing_pin"]) / 2
        history.append({"epoch": ep, "loss": total / len(tl), **m})
        flag = ""
        if mean_dice > best:
            best = mean_dice
            torch.save({"encoder": a.encoder, "dropout": a.dropout, "state_dict": model.state_dict()}, os.path.join(a.out, "best.pt"))
            flag = "  *saved*"
        torch.save({"encoder": a.encoder, "dropout": a.dropout, "state_dict": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": ep,
                    "best": best, "history": history}, last_path)
        print(f"epoch {ep:3d}  loss {total / len(tl):.4f}  val dice BF {m['dice_breech_face']:.4f} "
              f"FP {m['dice_firing_pin']:.4f}  ({time.time() - t0:.0f}s){flag}", flush=True)

    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    print(f"best mean val Dice {best:.4f}")


if __name__ == "__main__":
    main()
