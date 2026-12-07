"""Derive the five regions of the assignment from a breech-face / firing-pin segmentation.

Input : grayscale photo (H x W) and a label map (0 background, 1 breech face, 2 firing pin),
        e.g. the U-Net prediction.
Output: dict of boolean masks + the drag arrow, and an overlay image in the assignment's colours:
    1. breech-face impression  red          (U-Net class 1)
    2. aperture shear          green        (striated band inside the breech face, experimental)
    3. firing-pin shear        purple       (round core of the firing-pin impression)
    4. firing-pin impression   light blue   (part of the impression extending beyond the core)
    5. firing-pin drag         blue arrow   (core centre -> tip of the elongated part)

Geometry used for 3-5: the firing pin strikes as a round tip, so the largest circle inscribed
in the firing-pin mask (distance-transform maximum) is taken as the round core; anything
outside it is where the pin was dragged. The arrow points from the core centre to the farthest
point of that extension. A round impression with no extension yields no arrow.
"""
import cv2
import numpy as np

COLOURS = {  # BGR
    "breech_face": (0, 0, 220),
    "aperture_shear": (0, 200, 0),
    "fp_shear": (200, 60, 160),
    "fp_impression": (230, 220, 80),
}
ARROW = (255, 40, 0)


def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(mask, bool)
    return lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def fill_holes(mask):
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, cv2.FILLED)
    return out.astype(bool)


def split_firing_pin(fp, core_margin=1.08, min_ext_frac=0.06):
    """Return (core, extension, arrow) for a firing-pin mask. arrow = ((x0, y0), (x1, y1)) or None."""
    fp = fill_holes(largest_component(fp))
    if fp.sum() == 0:
        return fp, fp, None
    dist = cv2.distanceTransform(fp.astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
    r = dist[cy, cx] * core_margin
    yy, xx = np.mgrid[:fp.shape[0], :fp.shape[1]]
    core = fp & ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r)
    ext = fp & ~core
    ext = cv2.morphologyEx(ext.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    if ext.sum() < min_ext_frac * fp.sum():
        return core, np.zeros_like(fp), None
    ext = largest_component(ext)
    ey, ex = np.nonzero(ext)
    k = np.argmax((ey - cy) ** 2 + (ex - cx) ** 2)       # tip = farthest extension pixel
    return core, ext, ((int(cx), int(cy)), (int(ex[k]), int(ey[k])))


def aperture_shear(gray, bf, fp, sigma=4.0, min_frac=0.01, band=0.35):
    """Experimental: aperture shear leaves parallel striations next to the firing-pin aperture,
    i.e. strongly oriented texture close to the firing-pin impression. Structure-tensor coherence
    (1 = perfectly parallel lines) is computed inside the breech face, within `band` x the
    firing-pin radius of the firing-pin edge; the largest high-coherence blob is returned, or an
    empty mask if it is too small."""
    if bf.sum() == 0 or fp.sum() == 0:
        return np.zeros_like(bf)
    r_fp = np.sqrt(fp.sum() / np.pi)
    d_out = cv2.distanceTransform((~fp).astype(np.uint8), cv2.DIST_L2, 5)
    bf = bf & (d_out <= band * r_fp)
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), sigma) for v in (gx * gx, gy * gy, gx * gy))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    inner = cv2.erode(bf.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    vals = coh[inner]
    if vals.size == 0:
        return np.zeros_like(bf)
    cand = inner & (coh > max(0.6, np.percentile(vals, 90)))
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    blob = largest_component(cand)
    return blob if blob.sum() >= min_frac * bf.sum() else np.zeros_like(bf)


def derive_regions(gray, label, aspect=4 / 3):
    """`aspect` = true width/height of the photo. The NIST photos are 4:3 but the masks are
    512x512, so the geometry (circles, drag direction) is computed after undoing that squeeze,
    and the results are mapped back to the input grid."""
    h, w = label.shape
    W = int(round(w * aspect))
    g = cv2.resize(gray, (W, h), interpolation=cv2.INTER_LINEAR)
    lab = cv2.resize(label, (W, h), interpolation=cv2.INTER_NEAREST)
    bf, fp = lab == 1, lab == 2
    core, ext, arrow = split_firing_pin(fp)
    ap = aperture_shear(g, bf, fp)
    back = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    regions = {"breech_face": back(bf & ~ap), "aperture_shear": back(ap),
               "fp_shear": back(core), "fp_impression": back(ext)}
    if arrow is not None:
        arrow = tuple((int(round(x / aspect)), y) for x, y in arrow)
    return regions, arrow


def overlay(gray, regions, arrow, alpha=0.5):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    for k, col in COLOURS.items():
        m = regions.get(k)
        if m is not None and m.any():
            out[m] = ((1 - alpha) * out[m] + alpha * np.array(col)).astype(np.uint8)
    if arrow is not None:
        (x0, y0), (x1, y1) = arrow
        t = max(2, gray.shape[0] // 200)
        cv2.circle(out, (x0, y0), 4 * t, ARROW, t)
        cv2.arrowedLine(out, (x0, y0), (x1, y1), ARROW, t, tipLength=0.25)
    return out


def summary(regions, arrow, aspect=4 / 3):
    """Areas in pixels and drag angle in degrees in the true (un-squeezed) photo geometry
    (0 = right, 90 = down)."""
    s = {k: int(v.sum()) for k, v in regions.items()}
    if arrow is not None:
        (x0, y0), (x1, y1) = arrow
        dx, dy = (x1 - x0) * aspect, y1 - y0
        s["drag_angle_deg"] = float(np.degrees(np.arctan2(dy, dx)) % 360)
        s["drag_length_px"] = float(np.hypot(dx, dy))
    return s


def to_true_aspect(img, aspect=4 / 3):
    """Resize a 512x512 rendering back to the photo's real 4:3 shape for display."""
    h, w = img.shape[:2]
    return cv2.resize(img, (int(round(w * aspect)), h), interpolation=cv2.INTER_AREA)
