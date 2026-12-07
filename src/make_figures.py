"""Make the report figures, result tables and side-by-side outputs for the held-out test set.

Reads:  data/prepared (images, labels, splits.csv), runs/unet/test (ensemble + per-fold predictions,
        probabilities), runs/sam2_segmind/test/pred (optional), runs/hparam/results.csv,
        runs/unet/fold*/history.json
Writes: report/figures/*.png, report/results.json, report/per_image.csv,
        outputs/side_by_side/<name>.png (original | five-region mask from the U-Net | ground truth)

Usage:
    python src/make_figures.py
"""
import csv
import glob
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from regions import ARROW, COLOURS, derive_regions, overlay, to_true_aspect  # noqa: E402

DATA, UNET, SAM = "data/prepared", "runs/unet/test", "runs/sam2_segmind/test/pred"
FIG, OUT = "report/figures", "outputs/side_by_side"
CLS = {1: "Breech face", 2: "Firing pin"}
# Categorical slots 1-2 (methods) and 8/7 (classes) from the validated reference palette.
C_UNET, C_SAM = "#257de0", "#f47230"
C_CLS = {1: "#ec4647", 2: "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
})


def read_lbl(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def dice_iou(pred, gt, c):
    p, t = pred == c, gt == c
    inter, s = np.logical_and(p, t).sum(), p.sum() + t.sum()
    union = s - inter
    return (2 * inter / s if s else 1.0), (inter / union if union else 1.0)


def per_image_scores(names, pred_dir, method):
    rows = []
    for n in names:
        p = os.path.join(pred_dir, f"{n}.png")
        if not os.path.exists(p):
            continue
        pred, gt = read_lbl(p), read_lbl(os.path.join(DATA, "labels", f"{n}.png"))
        r = {"name": n, "method": method}
        for c, cname in CLS.items():
            d, i = dice_iou(pred, gt, c)
            r[f"dice_{cname}"], r[f"iou_{cname}"] = d, i
        rows.append(r)
    return pd.DataFrame(rows)


def fig_scores(df, path):
    """Per-image Dice, U-Net vs SAM2, one panel per class (same 0-1 scale)."""
    methods = [m for m in ["U-Net", "SAM2"] if m in set(df.method)]
    col = {"U-Net": C_UNET, "SAM2": C_SAM}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, cname in zip(axes, CLS.values()):
        for i, m in enumerate(methods):
            v = df[df.method == m][f"dice_{cname}"].values
            ax.boxplot(v, positions=[i], widths=0.45, showfliers=False, medianprops={"color": INK, "lw": 1.2},
                       boxprops={"color": INK2, "lw": 0.8}, whiskerprops={"color": INK2, "lw": 0.8},
                       capprops={"color": INK2, "lw": 0.8})
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=9, color=col[m], alpha=0.7,
                       edgecolors="white", linewidths=0.4, zorder=3)
            ax.text(i + 0.3, np.median(v), f"{np.median(v):.3f}", va="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(methods)), methods)
        ax.set_title(cname, loc="left", color=INK)
        ax.set_xlim(-0.5, len(methods) - 0.3)
    axes[0].set_ylabel("Dice per test image")
    lo = min(0.5, df[[f"dice_{c}" for c in CLS.values()]].values.min() - 0.02)
    axes[0].set_ylim(lo, 1.005)
    fig.savefig(path)
    plt.close(fig)


def fig_roc_pr(names, sam_df, path):
    """Pixel-level ROC and precision-recall curves of the U-Net ensemble; SAM2 (binary masks,
    no probabilities) is one operating point per class."""
    rng = np.random.default_rng(0)
    ys, ps = {1: [], 2: []}, {1: [], 2: []}
    sam_pts = {1: [0, 0, 0, 0], 2: [0, 0, 0, 0]}  # tp, fp, fn, tn
    for n in names:
        gt = read_lbl(os.path.join(DATA, "labels", f"{n}.png"))
        prob = np.load(os.path.join(UNET, "prob", f"{n}.npz"))["arr_0"].astype(np.float32)
        idx = rng.choice(gt.size, 20000, replace=False)
        for c in CLS:
            ys[c].append((gt.ravel() == c)[idx])
            ps[c].append(prob[c - 1].ravel()[idx])
        sp = os.path.join(SAM, f"{n}.png")
        if sam_df is not None and os.path.exists(sp):
            s = read_lbl(sp)
            for c in CLS:
                p, t = s == c, gt == c
                sam_pts[c] = [a + b for a, b in zip(sam_pts[c], [(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()])]
    out = {}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for c, cname in CLS.items():
        y, p = np.concatenate(ys[c]), np.concatenate(ps[c])
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        roc_auc, ap = auc(fpr, tpr), average_precision_score(y, p)
        out[cname] = {"roc_auc": roc_auc, "average_precision": ap}
        a1.plot(fpr, tpr, color=C_CLS[c], lw=2, label=f"{cname} (AUC {roc_auc:.4f})")
        a2.plot(rc, pr, color=C_CLS[c], lw=2, label=f"{cname} (AP {ap:.4f})")
        tp, fp_, fn, tn = sam_pts[c]
        if tp + fn > 0 and tp + fp_ > 0:
            a1.scatter(fp_ / (fp_ + tn), tp / (tp + fn), marker="D", s=40, color=C_CLS[c], edgecolors=INK, zorder=4)
            a2.scatter(tp / (tp + fn), tp / (tp + fp_), marker="D", s=40, color=C_CLS[c], edgecolors=INK, zorder=4)
    a1.set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(-0.005, 0.2), ylim=(0.6, 1.005))
    a1.set_title("ROC (U-Net, zoomed)", loc="left")
    a2.set(xlabel="Recall", ylabel="Precision", xlim=(0.6, 1.005), ylim=(0.6, 1.005))
    a2.set_title("Precision-recall (U-Net, zoomed)", loc="left")
    if sam_df is not None:
        for c, cname in CLS.items():
            a2.plot([], [], ls="none", marker="D", ms=5, color=C_CLS[c], mec=INK, label=f"{cname}, SAM2")
    for a in (a1, a2):
        a.legend(loc="lower left" if a is a2 else "lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return out


def tint(gray, lbl):
    o = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for c, col in ((1, (0, 0, 220)), (2, (200, 60, 160))):
        m = lbl == c
        o[m] = (0.5 * o[m] + 0.5 * np.array(col)).astype(np.uint8)
    return o


def fig_examples(df, path, k=3):
    """Best and worst test images by U-Net mean Dice. Columns = images (best k | worst k),
    rows = photo, ground truth, U-Net, SAM2 (so the figure is wide, not tall)."""
    u = df[df.method == "U-Net"].copy()
    u["mean"] = (u["dice_Breech face"] + u["dice_Firing pin"]) / 2
    u = u.sort_values("mean")
    picks = [("Best", r) for _, r in u.tail(k).iloc[::-1].iterrows()] + [("Worst", r) for _, r in u.head(k).iterrows()]
    has_sam = "SAM2" in set(df.method)
    rows = ["Photo", "Ground truth", "U-Net"] + (["SAM2"] if has_sam else [])
    fig, axes = plt.subplots(len(rows), len(picks), figsize=(1.16 * len(picks), 1.1 * len(rows)))
    for j, (tag, r) in enumerate(picks):
        n = r["name"]
        g = read_lbl(os.path.join(DATA, "images", f"{n}.png"))
        ims = [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), tint(g, read_lbl(os.path.join(DATA, "labels", f"{n}.png"))),
               tint(g, read_lbl(os.path.join(UNET, "pred", f"{n}.png")))]
        notes = ["", "", f"{r['dice_Breech face']:.3f} / {r['dice_Firing pin']:.3f}"]
        if has_sam:
            sp = os.path.join(SAM, f"{n}.png")
            ims.append(tint(g, read_lbl(sp)) if os.path.exists(sp) else np.full_like(ims[0], 255))
            s_r = df[(df.method == "SAM2") & (df.name == n)]
            notes.append(f"{s_r['dice_Breech face'].iloc[0]:.3f} / {s_r['dice_Firing pin'].iloc[0]:.3f}" if len(s_r) else "")
        for i, im in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(cv2.cvtColor(to_true_aspect(im), cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if notes[i]:
                ax.set_xlabel(notes[i], fontsize=6.5, labelpad=1.5, color=INK)
            if j == 0:
                ax.set_ylabel(rows[i], fontsize=8, color=INK)
        axes[0, j].set_title(f"{tag} {j % k + 1}\n{n[:20]}", fontsize=6.5, color=INK)
    fig.text(0.995, 0.005, "numbers under masks: Dice breech face / firing pin", ha="right", fontsize=6.5, color=INK2)
    fig.tight_layout(h_pad=1.0, w_pad=0.15)
    fig.savefig(path)
    plt.close(fig)


def fig_regions(names, path, k=4):
    """Five-region masks derived from the U-Net prediction."""
    fig, axes = plt.subplots(2, k, figsize=(1.75 * k, 2.9))
    # show the most informative cases: those with a drag arrow or aperture shear first
    info = []
    for n in names:
        g = read_lbl(os.path.join(DATA, "images", f"{n}.png"))
        reg, arrow = derive_regions(g, read_lbl(os.path.join(UNET, "pred", f"{n}.png")))
        info.append((-(arrow is not None) - reg["aperture_shear"].any(), n))
    sel = [n for _, n in sorted(info)][:k]
    for j, n in enumerate(sel):
        g = read_lbl(os.path.join(DATA, "images", f"{n}.png"))
        reg, arrow = derive_regions(g, read_lbl(os.path.join(UNET, "pred", f"{n}.png")))
        for i, im in enumerate([cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), overlay(g, reg, arrow)]):
            ax = axes[i, j]
            ax.imshow(cv2.cvtColor(to_true_aspect(im), cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0, j].set_title(n[:18], fontsize=7)
    axes[0, 0].set_ylabel("Original", fontsize=8)
    axes[1, 0].set_ylabel("Masked", fontsize=8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rgb = lambda c: tuple(v / 255 for v in c[::-1])
    names_ = {"breech_face": "Breech face", "aperture_shear": "Aperture shear", "fp_shear": "Firing-pin shear",
              "fp_impression": "Firing-pin impression"}
    handles = [Patch(color=rgb(COLOURS[key]), label=lab) for key, lab in names_.items()]
    handles.append(Line2D([], [], color=rgb(ARROW), lw=2, marker=">", label="Firing-pin drag"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    fig.savefig(path)
    plt.close(fig)


def fig_training(path):
    """(a) learning-rate x dropout search on fold 0, (b) validation Dice per epoch for each fold."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1, 1.4]})
    hp = pd.read_csv("runs/hparam/results.csv")
    piv = hp.pivot(index="dropout", columns="lr", values="mean_dice").sort_index()
    im = a1.imshow(piv.values, cmap="Blues", aspect="auto", vmin=piv.values.min() - 0.004, vmax=piv.values.max())
    for (i, j), v in np.ndenumerate(piv.values):
        a1.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=8,
                color="white" if v > piv.values.mean() else INK)
    a1.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
    a1.set_yticks(range(piv.shape[0]), [f"{r:g}" for r in piv.index])
    a1.set(xlabel="Learning rate", ylabel="Dropout")
    a1.set_title("Search: mean val Dice (fold 0)", loc="left")
    a1.grid(False)
    slots = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    for k, h in enumerate(sorted(glob.glob("runs/unet/fold*/history.json"))):
        hist = json.load(open(h))
        ep = [x["epoch"] for x in hist]
        md = [(x["dice_breech_face"] + x["dice_firing_pin"]) / 2 for x in hist]
        a2.plot(ep, md, color=slots[k % 4], lw=2, label=f"Fold {k}")
    a2.set(xlabel="Epoch", ylabel="Mean val Dice")
    a2.set_ylim(0.9, 1.0)
    a2.set_title("4-fold cross-validation", loc="left")
    a2.legend(ncol=2, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def side_by_side(names):
    os.makedirs(OUT, exist_ok=True)
    for n in names:
        g = read_lbl(os.path.join(DATA, "images", f"{n}.png"))
        reg, arrow = derive_regions(g, read_lbl(os.path.join(UNET, "pred", f"{n}.png")))
        gt = tint(g, read_lbl(os.path.join(DATA, "labels", f"{n}.png")))
        row = [to_true_aspect(x) for x in (cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), overlay(g, reg, arrow), gt)]
        for x, t in zip(row, ("original", "automatic mask (U-Net)", "ground truth")):
            cv2.putText(x, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUT, f"{n}.png"), np.hstack(row))


def write_tex(res):
    """Numbers and the per-firearm table for report/report_short.tex."""
    ms = lambda d: f"{d['mean']:.3f} $\\pm$ {d['std']:.3f}"
    nums = {}
    for m, p in (("U-Net", "U"), ("SAM2", "S")):
        r = res["methods"].get(m)
        for c, t in (("Breech face", "BF"), ("Firing pin", "FP")):
            nums[f"{p}{t}d"] = ms(r[f"dice_{c}"]) if r else "--"
            nums[f"{p}{t}i"] = ms(r[f"iou_{c}"]) if r else "--"
    for c, t in (("Breech face", "BF"), ("Firing pin", "FP")):
        d = res["unet_single_fold_test_dice"][c]
        nums[f"U{t}dfold"] = f"{d['mean']:.4f} $\\pm$ {d['std']:.4f}"
        nums[f"U{t}auc"] = f"{res['unet_pixel_auc'][c]['roc_auc']:.4f}"
        nums[f"U{t}ap"] = f"{res['unet_pixel_auc'][c]['average_precision']:.4f}"
    nums["UMIN"] = f"{np.floor(res['unet_min_dice'] * 100) / 100:.2f}"
    nums["FOLDSTD"] = f"{max(v['std'] for v in res['unet_single_fold_test_dice'].values()):.4f}"
    if os.path.exists("runs/hparam/results.csv"):
        b = pd.read_csv("runs/hparam/results.csv").iloc[0]
        nums["HPbest"] = f"learning rate {b.lr:g}, dropout {b.dropout:g}"
    with open("report/numbers.tex", "w") as f:
        f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nums.items())
    f2 = lambda a, b: f"{a:.3f} / {b:.3f}" if a is not None and not pd.isna(a) else "--"
    lines = ["\\begin{tabular}{llrrrcc}", "\\toprule",
             "Study & Firearm & Images & Cases & Test img. & U-Net Dice & SAM\\,2 Dice \\\\", "\\midrule"]
    for r in res["per_firearm"]:
        lines.append(f"{r['study']} & {r['firearm'].replace(' (NBIDE)', '')} & {r['images']} & {r['cases']} & "
                     f"{r['test_images']} & {f2(r['U-Net dice Breech face'], r['U-Net dice Firing pin'])} & "
                     f"{f2(r['SAM2 dice Breech face'], r['SAM2 dice Firing pin'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open("report/firearm_table.tex", "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(DATA, "splits.csv")) as f:
        rows = list(csv.DictReader(f))
    names = [r["name"] for r in rows if r["split"] == "test"]
    study = {r["name"]: r["study"] for r in rows}

    parts = [per_image_scores(names, os.path.join(UNET, "pred"), "U-Net")]
    for k in range(4):
        parts.append(per_image_scores(names, os.path.join(UNET, f"fold{k}", "pred"), f"U-Net fold {k}"))
    sam = per_image_scores(names, SAM, "SAM2") if os.path.isdir(SAM) else None
    if sam is not None and len(sam):
        parts.append(sam)
    df = pd.concat(parts, ignore_index=True)
    df["study"] = df.name.map(study)
    df.to_csv("report/per_image.csv", index=False)

    main_df = df[df.method.isin(["U-Net", "SAM2"])]
    results = {"n_test_images": len(names), "methods": {}}
    for m, g in main_df.groupby("method"):
        results["methods"][m] = {f"{k}_{c}": {"mean": float(g[f"{k}_{c}"].mean()), "std": float(g[f"{k}_{c}"].std())}
                                 for k in ("dice", "iou") for c in CLS.values()} | {"n": len(g)}
    folds = df[df.method.str.startswith("U-Net fold")].groupby("method")[[f"dice_{c}" for c in CLS.values()]].mean()
    results["unet_single_fold_test_dice"] = {c: {"mean": float(folds[f"dice_{c}"].mean()), "std": float(folds[f"dice_{c}"].std())}
                                            for c in CLS.values()}
    # Per-firearm table: dataset counts + test Dice of each method.
    firearm = {"Cary Persistence": "Ruger P89", "DeKinder-Tulleners": "Sig Sauer P226", "Fadul (2011)": "Ruger P95",
               "Hamby Hi-Point C9 Slides": "Hi-Point C9", "NBIDE": "mixed (NBIDE)"}
    tab = []
    for s in sorted({r["study"] for r in rows}):
        sr = [r for r in rows if r["study"] == s]
        row = {"study": s, "firearm": firearm.get(s, "?"), "images": len(sr), "cases": len({r["case"] for r in sr}),
               "test_images": sum(r["split"] == "test" for r in sr)}
        for m in ("U-Net", "SAM2"):
            g = df[(df.method == m) & (df.study == s)]
            for c in CLS.values():
                row[f"{m} dice {c}"] = round(float(g[f"dice_{c}"].mean()), 4) if len(g) else None
        tab.append(row)
    pd.DataFrame(tab).to_csv("report/per_firearm.csv", index=False)
    results["per_firearm"] = tab

    fig_scores(main_df, os.path.join(FIG, "fig_scores.png"))
    results["unet_pixel_auc"] = fig_roc_pr(names, sam, os.path.join(FIG, "fig_roc_pr.png"))
    fig_examples(main_df, os.path.join(FIG, "fig_examples.png"))
    fig_regions(names, os.path.join(FIG, "fig_regions.png"))
    if os.path.exists("runs/hparam/results.csv"):
        fig_training(os.path.join(FIG, "fig_training.png"))
    side_by_side(names)
    u = main_df[main_df.method == "U-Net"]
    results["unet_min_dice"] = float(u[[f"dice_{c}" for c in CLS.values()]].values.min())
    with open("report/results.json", "w") as f:
        json.dump(results, f, indent=1)
    write_tex(results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
