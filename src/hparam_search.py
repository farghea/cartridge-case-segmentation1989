"""Small grid search over learning rate and dropout on one cross-validation fold.

Each configuration is trained with src/train_unet.py on fold 0 (validation = fold 0, test set
untouched) and ranked by the best mean validation Dice (breech face + firing pin) / 2.
Finished configurations are skipped, unfinished ones are resumed, so the script can be re-run.

Usage:
    python src/hparam_search.py --out runs/hparam --epochs 20
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys

LRS = [1e-4, 3e-4, 1e-3]
DROPOUTS = [0.0, 0.2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--out", default="runs/hparam")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()

    results = []
    for lr, do in itertools.product(LRS, DROPOUTS):
        run = os.path.join(a.out, f"lr{lr:g}_do{do:g}")
        hist_path = os.path.join(run, "history.json")
        done = os.path.exists(hist_path) and len(json.load(open(hist_path))) >= a.epochs
        if not done:
            print(f"--- training lr={lr:g} dropout={do:g}", flush=True)
            subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "train_unet.py"),
                            "--data", a.data, "--fold", str(a.fold), "--out", run, "--epochs", str(a.epochs),
                            "--lr", str(lr), "--dropout", str(do), "--resume"], check=True)
        hist = json.load(open(hist_path))
        best = max(hist, key=lambda h: h["dice_breech_face"] + h["dice_firing_pin"])
        results.append({"lr": lr, "dropout": do, "best_epoch": best["epoch"],
                        "dice_breech_face": round(best["dice_breech_face"], 4),
                        "dice_firing_pin": round(best["dice_firing_pin"], 4),
                        "mean_dice": round((best["dice_breech_face"] + best["dice_firing_pin"]) / 2, 4)})

    results.sort(key=lambda r: -r["mean_dice"])
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("\nrank  lr       dropout  epoch  Dice BF  Dice FP  mean")
    for i, r in enumerate(results, 1):
        print(f"{i:4d}  {r['lr']:<8g} {r['dropout']:<8g} {r['best_epoch']:5d}  {r['dice_breech_face']:.4f}   "
              f"{r['dice_firing_pin']:.4f}   {r['mean_dice']:.4f}")
    print(f"BEST: lr={results[0]['lr']:g} dropout={results[0]['dropout']:g}")


if __name__ == "__main__":
    main()
