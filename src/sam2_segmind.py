"""Point-prompted SAM 2 baseline through the Segmind hosted API (no local GPU).

Model: Segmind "sam-v2-image" (https://www.segmind.com/models/sam-v2-image/api). Its API takes
a text prompt or point prompts ("coordinates", plus "remove_coordinates" for negative points);
it has no box prompt. With "prompt" left empty the points are used. The response is a
512x512 JPEG, white mask on black. Each call costs about $0.0012 (X-Cost response header).

Prompts are taken from the ground-truth label, so the score is a best-case (oracle-prompt) result:
    firing pin  : the most interior pixel (distance-transform maximum) plus N_FP points on a
                  circle around it, inside the mask
    breech face : N_BF points along the middle of the ring, at evenly spaced angles

Per-class strategies (how the points become calls):
    single      all positive points in one call
    single_neg  one call; the other class's points are sent as negative points
    union       one call per positive point, masks OR-ed
    union_neg   like union, with the other class's points as negatives
    center      firing pin only: the interior point alone

Final label map: breech face = its mask minus the firing-pin mask, firing pin wins (0/1/2).

Every API response is cached under <out>/cache/ keyed by image + prompt, so re-runs and
strategies that share calls cost nothing. The key is read from SEGMIND_API_KEY or .env
and never printed.

Outputs (under --out, default runs/sam2_segmind):
    <split>/pred/<name>.png          final label map (0/1/2)
    <split>/{breech_face,firing_pin}/<name>.png   binary masks before merging (0/255)
    calls.csv                        name, class, seconds, http_status, cost, remaining_credits

Usage:
    python src/sam2_segmind.py --split test --dry-run
    python src/sam2_segmind.py --split test        # default: one call per class ("single")
"""
import argparse
import base64
import csv
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "prepared")
URL = "https://api.segmind.com/v1/sam-v2-image"
CLASSES = {1: "breech_face", 2: "firing_pin"}
SIZE = 512
N_FP, N_BF = 4, 8
COST_PER_CALL = 0.0015  # estimate; measured X-Cost was $0.0012075 per call


# ---------------------------------------------------------------- key and data
def load_key():
    """API key from the environment or from <project>/.env. Never printed."""
    key = os.environ.get("SEGMIND_API_KEY", "").strip()
    env = os.path.join(ROOT, ".env")
    if not key and os.path.exists(env):
        with open(env) as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k.strip() == "SEGMIND_API_KEY":
                    key = v.strip().strip('"').strip("'")
    return key or None


def split_names(split):
    with open(os.path.join(DATA, "splits.csv")) as f:
        return [r["name"] for r in csv.DictReader(f) if r["split"] == split]


def read(name):
    img = cv2.imread(os.path.join(DATA, "images", name + ".png"), cv2.IMREAD_GRAYSCALE)
    lbl = cv2.imread(os.path.join(DATA, "labels", name + ".png"), cv2.IMREAD_GRAYSCALE)
    return img, lbl


def png_b64(img):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return base64.b64encode(buf.tobytes()).decode()


# ---------------------------------------------------------------- prompt points
def interior_point(mask):
    """Pixel of the mask farthest from its border, as (x, y), and that distance."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(d), d.shape)
    return (int(x), int(y)), float(d[y, x])


def fp_points(lbl, n=N_FP):
    """Firing pin: interior point first, then n points on a circle of 0.6 x the inscribed radius."""
    m = lbl == 2
    if not m.any():
        return []
    (cx, cy), r = interior_point(m)
    pts = [(cx, cy)]
    for a in np.arange(n) * 2 * np.pi / n:
        x, y = int(round(cx + 0.6 * r * np.cos(a))), int(round(cy + 0.6 * r * np.sin(a)))
        if 0 <= x < SIZE and 0 <= y < SIZE and m[y, x] and (x, y) not in pts:
            pts.append((x, y))
    return pts


def ring_points(lbl, n=N_BF):
    """Breech face: for n evenly spaced angles, the middle of the ring along a ray from the centre."""
    m = lbl == 1
    if not m.any():
        return []
    ys, xs = np.nonzero(lbl > 0)  # centre of the whole primer disc (ring + firing pin)
    cx, cy = xs.mean(), ys.mean()
    pts = []
    for a in np.arange(n) * 2 * np.pi / n + np.pi / n:
        r = np.arange(0, SIZE, 0.5)
        x = np.round(cx + r * np.cos(a)).astype(int)
        y = np.round(cy + r * np.sin(a)).astype(int)
        ok = (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)
        x, y = x[ok], y[ok]
        hit = np.nonzero(m[y, x])[0]
        if len(hit):
            k = hit[len(hit) // 2]
            if (int(x[k]), int(y[k])) not in pts:
                pts.append((int(x[k]), int(y[k])))
    return pts


def fmt(pts):
    """Segmind format: a single point is [x,y], several are [[x,y],...]."""
    return json.dumps(list(pts[0]) if len(pts) == 1 else [list(p) for p in pts])


def plan(lbl, cls, strategy):
    """List of (coordinates, remove_coordinates) prompts for one class; the masks are OR-ed."""
    fp, bf = fp_points(lbl), ring_points(lbl)
    pos, other = (fp, bf) if cls == 2 else (bf, fp)
    if not pos:
        return []
    neg = other if strategy.endswith("_neg") else []
    if strategy == "center":
        return [([pos[0]], [])]
    if strategy.startswith("single"):
        return [(pos, neg)]
    if strategy.startswith("union"):
        return [([p], neg) for p in pos]
    raise ValueError(strategy)


# ---------------------------------------------------------------- API
class Client:
    """Cached, logged, budget-guarded calls to sam-v2-image."""

    def __init__(self, out, max_cost, min_credits, workers=4):
        self.cache = os.path.join(out, "cache")
        os.makedirs(self.cache, exist_ok=True)
        self.log_path = os.path.join(out, "calls.csv")
        self.max_cost, self.min_credits, self.workers = max_cost, min_credits, workers
        self.spent, self.n_calls, self.stop = 0.0, 0, None
        self.lock = threading.Lock()
        self.key = None

    def cache_path(self, name, coords, remove):
        h = hashlib.sha1(f"{name}|{coords}|{remove}".encode()).hexdigest()[:16]
        return os.path.join(self.cache, f"{name}_{h}.jpg")

    def needed(self, jobs):
        return [j for j in jobs if not os.path.exists(self.cache_path(*j[:3]))]

    def _log(self, row):
        with self.lock:
            new = not os.path.exists(self.log_path)
            with open(self.log_path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["name", "class", "seconds", "http_status", "cost", "remaining_credits"])
                w.writerow(row)

    def _one(self, job, img_b64):
        name, coords, remove, cname = job
        path = self.cache_path(name, coords, remove)
        if os.path.exists(path) or self.stop:
            return
        payload = {"image": img_b64, "prompt": "", "coordinates": coords,
                   "overlay_mask": False, "base64": False}
        if remove:
            payload["remove_coordinates"] = remove
        t0, r = time.time(), None
        for attempt in range(6):
            try:
                r = requests.post(URL, json=payload, headers={"x-api-key": self.key}, timeout=300)
            except requests.RequestException as e:
                print(f"    network error {type(e).__name__}", flush=True)
                r = None
            if r is not None and r.status_code != 429 and r.status_code < 500:
                break
            time.sleep(2 ** (attempt + 1))
        status = r.status_code if r is not None else -1
        cost = float(r.headers.get("X-Cost", COST_PER_CALL)) if status == 200 else 0.0
        credits = r.headers.get("X-remaining-credits", "") if r is not None else ""
        self._log([name, cname, f"{time.time() - t0:.2f}", status, cost, credits])
        with self.lock:
            self.spent += cost
            self.n_calls += 1
            if status in (401, 403, 406):
                self.stop = f"HTTP {status}"
            elif self.spent > self.max_cost:
                self.stop = f"spent ${self.spent:.3f} > --max-cost"
            elif credits and float(credits) < self.min_credits:
                self.stop = f"remaining credits {credits} < --min-credits"
        if status != 200 or not r.headers.get("content-type", "").startswith("image/"):
            print(f"  {name} {cname}: HTTP {status} {r.text[:200] if r is not None else ''}", flush=True)
            return
        with open(path, "wb") as f:
            f.write(r.content)

    def run(self, jobs_by_image):
        """jobs_by_image: {name: [(name, coords, remove, cname), ...]}; fetches all uncached calls."""
        if self.key is None:
            self.key = load_key()
            if not self.key:
                sys.exit("No SEGMIND_API_KEY in the environment or .env; nothing sent.")
        with ThreadPoolExecutor(self.workers) as ex:
            for i, (name, jobs) in enumerate(jobs_by_image.items(), 1):
                jobs = self.needed(jobs)
                if not jobs:
                    continue
                img_b64 = png_b64(read(name)[0])
                list(ex.map(lambda j: self._one(j, img_b64), jobs))
                print(f"[{i}/{len(jobs_by_image)}] {name}: {len(jobs)} calls, "
                      f"run total ${self.spent:.4f}", flush=True)
                if self.stop:
                    sys.exit(f"Stopping: {self.stop}")

    def mask(self, name, prompts):
        """OR of the cached masks of a list of prompts (None if any is missing)."""
        m = np.zeros((SIZE, SIZE), bool)
        for coords, remove in prompts:
            p = self.cache_path(name, coords, remove)
            if not os.path.exists(p):
                return None
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            m |= cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127
        return m


def jobs_for(name, lbl, strategies):
    """API jobs for one image. strategies = {cls: strategy}."""
    out = []
    for c, s in strategies.items():
        for pos, neg in plan(lbl, c, s):
            out.append((name, fmt(pos), fmt(neg) if neg else "", CLASSES[c]))
    return out


def prompts_for(lbl, cls, strategy):
    return [(fmt(p), fmt(n) if n else "") for p, n in plan(lbl, cls, strategy)]


def merge(bf, fp):
    pred = np.zeros((SIZE, SIZE), np.uint8)
    pred[bf] = 1
    pred[fp] = 2  # firing pin wins
    return pred


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="test")
    ap.add_argument("--names", default="", help="comma-separated subset of names")
    ap.add_argument("--fp-strategy", default="single", choices=["single", "single_neg", "union", "union_neg", "center"])
    ap.add_argument("--bf-strategy", default="single", choices=["single", "single_neg", "union", "union_neg"])
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "sam2_segmind"))
    ap.add_argument("--limit", type=int, default=0, help="at most N images")
    ap.add_argument("--dry-run", action="store_true", help="print calls and cost, send nothing")
    ap.add_argument("--max-cost", type=float, default=6.0, help="USD cap for this run")
    ap.add_argument("--min-credits", type=float, default=1.0, help="stop below this account balance")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    names = a.names.split(",") if a.names else split_names(a.split)
    if a.limit:
        names = names[:a.limit]
    strategies = {1: a.bf_strategy, 2: a.fp_strategy}
    client = Client(a.out, a.max_cost, a.min_credits, a.workers)
    labels = {n: read(n)[1] for n in names}
    jobs = {n: jobs_for(n, labels[n], strategies) for n in names}
    todo = sum(len(client.needed(j)) for j in jobs.values())
    est = todo * COST_PER_CALL
    print(f"{len(names)} images, {sum(map(len, jobs.values()))} calls in total, {todo} not cached; "
          f"estimated cost ${est:.2f} (at ${COST_PER_CALL}/call)")
    if a.dry_run:
        return
    if est > a.max_cost:
        sys.exit(f"Estimated ${est:.2f} > --max-cost ${a.max_cost:.2f}; nothing sent.")
    if todo:
        client.run(jobs)

    d = os.path.join(a.out, a.split)
    for sub in ("pred",) + tuple(CLASSES.values()):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    done = 0
    for n in names:
        m = {c: client.mask(n, prompts_for(labels[n], c, s)) for c, s in strategies.items()}
        if any(v is None for v in m.values()):
            continue
        for c, cname in CLASSES.items():
            cv2.imwrite(os.path.join(d, cname, n + ".png"), m[c].astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(d, "pred", n + ".png"), merge(m[1], m[2]))
        done += 1
    print(f"{done}/{len(names)} label maps in {d}/pred; spent this run ${client.spent:.4f} "
          f"over {client.n_calls} calls")


if __name__ == "__main__":
    main()
