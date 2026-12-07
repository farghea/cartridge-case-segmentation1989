"""Compare SAM 2 point-prompt strategies on a few CV images (never test images).

Every strategy is run on the same CV images (shared calls are cached, so they are paid once).
The firing-pin strategy is chosen first by mean Dice; the breech-face strategies are then
scored both raw and after subtracting that firing-pin mask (firing pin wins), which is how
the final label map is built.

Writes runs/sam2_segmind/tuning.csv (strategy, image, class, dice) and prints a summary.

Usage:
    python src/sam2_tune.py --n 8 --max-cost 1.5
"""
import argparse
import csv
import os
import random

import numpy as np

import sam2_segmind as S

FP_STRATEGIES = ["center", "single", "single_neg", "union", "union_neg"]
BF_STRATEGIES = ["single", "single_neg", "union", "union_neg"]


def dice(p, t):
    s = p.sum() + t.sum()
    return 2 * (p & t).sum() / s if s else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="number of CV images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(S.ROOT, "runs", "sam2_segmind"))
    ap.add_argument("--max-cost", type=float, default=1.5)
    ap.add_argument("--min-credits", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cached-only", action="store_true",
                    help="send nothing; score only the images whose calls are all cached")
    a = ap.parse_args()

    random.seed(a.seed)
    names = random.sample(S.split_names("cv"), a.n)
    labels = {n: S.read(n)[1] for n in names}
    client = S.Client(a.out, a.max_cost, a.min_credits)

    jobs = {}
    for n in names:
        js = []
        for s in FP_STRATEGIES:
            js += S.jobs_for(n, labels[n], {2: s})
        for s in BF_STRATEGIES:
            js += S.jobs_for(n, labels[n], {1: s})
        jobs[n] = list(dict.fromkeys(js))  # drop duplicate calls
    if a.cached_only:
        names = [n for n in names if not client.needed(jobs[n])]
        jobs = {n: jobs[n] for n in names}
    todo = sum(len(client.needed(j)) for j in jobs.values())
    print(f"CV images: {names}\n{todo} uncached calls, estimated ${todo * S.COST_PER_CALL:.2f}")
    if a.dry_run:
        return
    if todo * S.COST_PER_CALL > a.max_cost:
        raise SystemExit("estimate above --max-cost")
    if todo:
        client.run(jobs)

    rows, fp_masks = [], {}
    for s in FP_STRATEGIES:
        for n in names:
            m = client.mask(n, S.prompts_for(labels[n], 2, s))
            fp_masks[s, n] = m
            rows.append([s, n, "firing_pin", dice(m, labels[n] == 2)])
    fp_mean = {s: np.mean([r[3] for r in rows if r[0] == s]) for s in FP_STRATEGIES}
    best_fp = max(fp_mean, key=fp_mean.get)
    for s in BF_STRATEGIES:
        for n in names:
            m = client.mask(n, S.prompts_for(labels[n], 1, s))
            rows.append([s, n, "breech_face_raw", dice(m, labels[n] == 1)])
            rows.append([s, n, "breech_face", dice(m & ~fp_masks[best_fp, n], labels[n] == 1)])

    with open(os.path.join(a.out, "tuning.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "image", "class", "dice"])
        w.writerows([r[:3] + [f"{r[3]:.4f}"] for r in rows])

    print(f"\n{'class':<16} {'strategy':<11} {'mean Dice':>9}")
    for cls in ("firing_pin", "breech_face_raw", "breech_face"):
        for s in dict.fromkeys(r[0] for r in rows if r[2] == cls):
            v = [r[3] for r in rows if r[0] == s and r[2] == cls]
            print(f"{cls:<16} {s:<11} {np.mean(v):>9.4f}")
    print(f"(breech_face = raw mask minus the '{best_fp}' firing-pin mask)")
    print(f"spent this run ${client.spent:.4f} over {client.n_calls} calls")


if __name__ == "__main__":
    main()
