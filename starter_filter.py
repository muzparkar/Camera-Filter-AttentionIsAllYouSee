import os
import sys
import atexit
import numpy as np
import cv2

# ---- knobs (override from the shell, e.g. GRADIENT=1 PAINT=0 python evaluate.py filter.py --hard) ----
GRADIENT = os.environ.get("GRADIENT", "0") == "1"   # 1 = fit a light plane over the plate, 0 = one gain per channel
PAINT = os.environ.get("PAINT", "1") == "1"         # 1 = repaint each read circle with its robust colour
DEBUG = os.environ.get("FILTER_DEBUG", "0") == "1"  # 1 = raise errors instead of returning the raw photo
STATS = os.environ.get("FILTER_STATS", "0") == "1"  # 1 = print how many wells were flagged, and why, at exit

SPOT_OUTLIER = float(os.environ.get("SPOT_OUTLIER", 0.12))              # |log gain| deviation: plastic spot is "bad"
KEEP_DE = float(os.environ.get("KEEP_DE", 7.0))                         # Lab distance: pixel agrees with well colour
DISC = float(os.environ.get("DISC", 0.75))                              # fraction of the radius used for the colour
FLAG_OUTLIER_FRAC = float(os.environ.get("FLAG_OUTLIER_FRAC", 0.25))    # flag if more pixels than this disagree
FLAG_SPOT_RES = float(os.environ.get("FLAG_SPOT_RES", 0.10))            # flag if nearby plastic deviates this much
# -------------------------------------------------------------------------------------------------------

_s = np.arange(256, dtype=np.float32) / 255.0
_LIN = np.where(_s <= 0.04045, _s / 12.92, ((_s + 0.055) / 1.055) ** 2.4).astype(np.float32)

_stats = {"photos": 0, "wells": 0, "flag_outlier": 0, "flag_shadow": 0, "flag_saturated": 0, "flag_total": 0}


def _print_stats():
    if _stats["wells"]:
        w = _stats["wells"]
        print("[filter stats] photos %d, wells %d | flagged %.1f%% (outlier %.1f%%, shadow %.1f%%, saturated %.1f%%)"
              % (_stats["photos"], w, 100 * _stats["flag_total"] / w, 100 * _stats["flag_outlier"] / w,
                 100 * _stats["flag_shadow"] / w, 100 * _stats["flag_saturated"] / w), file=sys.stderr)


if STATS:
    atexit.register(_print_stats)


def _to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def _spots(wells):
    """Centres of the 15 bare-plastic junctions between four neighbouring wells."""
    pts = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            p = np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0)
            pts.append(p)
    return np.array(pts, dtype=np.float64)


def _light_model(lin, info):
    wells = info["wells"]
    H, W = lin.shape[:2]
    ref = _LIN[np.array(info["plastic"], dtype=np.uint8)]
    pts = _spots(wells)
    rmed = float(np.median(list(info["radius"].values())))
    h = max(2, int(0.15 * rmed))
    obs = []
    for x, y in pts.astype(int):
        patch = lin[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1].reshape(-1, 3)
        obs.append(np.median(patch, axis=0))
    obs = np.maximum(np.array(obs), 1e-4)
    logr = np.log(ref[None, :] / obs)                      # (K,3): log gain needed at each spot

    med = np.median(logr, axis=0)
    good = np.max(np.abs(logr - med), axis=1) < SPOT_OUTLIER
    if good.sum() < 6:
        good = np.ones(len(pts), bool)

    xn = (pts[:, 0] - W / 2) / W
    yn = (pts[:, 1] - H / 2) / W
    A = np.stack([np.ones(len(pts)), xn, yn], axis=1)
    coef = np.zeros((3, 3))
    if GRADIENT and good.sum() >= 8:
        for _ in range(3):                                 # robust refit
            coef = np.linalg.lstsq(A[good], logr[good], rcond=None)[0]
            res = np.max(np.abs(A @ coef - logr), axis=1)
            new = res < max(SPOT_OUTLIER, 2.5 * np.median(res[good]))
            if new.sum() < 8 or (new == good).all():
                break
            good = new
    else:
        coef[0] = np.median(logr[good], axis=0)
    resid = np.max(np.abs(A @ coef - logr), axis=1)        # per-spot deviation from the fitted light

    xs = (np.arange(W) - W / 2) / W
    ys = (np.arange(H) - H / 2) / W
    gmap = np.exp(coef[0][None, None, :] + coef[1][None, None, :] * xs[None, :, None]
                  + coef[2][None, None, :] * ys[:, None, None])
    return np.clip(gmap, 0.4, 2.5).astype(np.float32), pts, resid


def correct(image, info):
    if DEBUG:
        return _correct(image, info)
    try:
        return _correct(image, info)
    except Exception:
        return image


def _correct(image, info):
    wells, radii = info["wells"], info["radius"]
    H, W = image.shape[:2]
    lin = _LIN[image]
    gmap, spots, spot_res = _light_model(lin, info)
    out = np.clip(_to_srgb(lin * gmap) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    bad = []
    _stats["photos"] += 1
    lab_img = cv2.cvtColor(out.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    for name, (cx, cy) in wells.items():
        r = float(radii[name])
        x0, x1 = max(0, int(cx - r - 1)), min(W, int(cx + r + 2))
        y0, y1 = max(0, int(cy - r - 1)), min(H, int(cy + r + 2))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        inner = d2 <= (DISC * r) ** 2
        lab = lab_img[y0:y1, x0:x1][inner]
        raw = image[y0:y1, x0:x1][inner]
        n_all = len(lab)
        if n_all < 10:
            continue
        _stats["wells"] += 1
        ok = raw.min(axis=1) < 250                         # drop saturated (lamp glare) pixels
        if ok.sum() < 10:
            bad.append(name)
            _stats["flag_saturated"] += 1
            _stats["flag_total"] += 1
            continue
        m = np.median(lab[ok], axis=0)
        keep = ok
        for _ in range(4):                                 # mode-seeking refinement
            keep = ok & (np.linalg.norm(lab - m, axis=1) < KEEP_DE)
            if keep.sum() < 10:
                break
            m = np.median(lab[keep], axis=0)
        frac_out = 1.0 - keep.sum() / n_all

        # plastic next to this well vs fitted light: shadow / hand
        dist = np.linalg.norm(spots - np.array([cx, cy]), axis=1)
        near = np.argsort(dist)[:4]
        shadow = float(np.mean(spot_res[near])) > FLAG_SPOT_RES
        outlier = frac_out > FLAG_OUTLIER_FRAC

        if outlier or shadow:
            bad.append(name)
            _stats["flag_total"] += 1
            _stats["flag_outlier"] += int(outlier)
            _stats["flag_shadow"] += int(shadow)
        if PAINT and frac_out < 0.5 and keep.sum() >= 10:
            rgb = cv2.cvtColor(m.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0]
            rgb = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
            disc = d2 <= r * r
            sub = out[y0:y1, x0:x1]
            sub[disc] = rgb
    return out, bad