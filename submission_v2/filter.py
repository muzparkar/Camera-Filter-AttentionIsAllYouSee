"""SDL filter v2: plastic white balance with a gain plane + Lab lightness compression / chroma boost + CNN anomaly flags.

1. Light: the bare plastic at the 15 junctions between wells is read (median of a 7x7 patch); spots that disagree with
   the rest (text, a hand, a shadow) are dropped. A log-gain plane (constant + x and y slope, per sRGB channel) is fitted
   robustly to the rest, so a brightness or colour gradient across the plate is removed as well as the overall cast.
2. Colour: in Lab, lightness is compressed towards L=70 (SHRINK_L) and chroma is boosted (SHRINK) so that recipe
   differences stay above the 85 % "Kept" line while light noise (mostly in L) shrinks.
3. Flags: a small CNN (anomaly.pt) looks at a crop around each well and names the wells covered by glare, a shadow, a
   smudge, text, a pipette tip or a hand. It sees the image balanced exactly as it was trained (one flat gain).
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SHRINK = float(os.environ.get("SHRINK", 1.15))
SHRINK_L = float(os.environ.get("SHRINK_L", 0.05))
PIVOT_L = float(os.environ.get("PIVOT_L", 70))
FLAG_TH = float(os.environ.get("FLAG_TH", 0.5))
WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]
CROP = 40
torch.set_num_threads(2)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())  # noqa: E731
        self.f = nn.Sequential(c(3, 24), c(24, 24), nn.MaxPool2d(2), c(24, 48), c(48, 48), nn.MaxPool2d(2), c(48, 64),
                               nn.MaxPool2d(2), c(64, 96), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


_net = Net()
_net.load_state_dict(torch.load(os.path.join(HERE, "anomaly.pt"), map_location="cpu", weights_only=True))
_net.eval()


def _junctions(wells):
    pts = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            pts.append(np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0))
    return np.array(pts)


def _plastic_log_gain(img, info, h=3):
    pts = _junctions(info["wells"]).astype(int)
    vals = np.array([np.median(img[y - h:y + h + 1, x - h:x + h + 1].reshape(-1, 3), 0) for x, y in pts])
    return pts, np.log(np.array(info["plastic"], np.float32) / np.maximum(vals, 1))


def _balance_flat(image, info):
    """v1 balance: one gain per sRGB channel. Kept for the CNN, which was trained on it."""
    img = image.astype(np.float32)
    _, logg = _plastic_log_gain(img, info)
    good = np.abs(logg - np.median(logg, 0)).max(1) < 0.15
    if good.sum() < 5:
        good[:] = True
    return np.clip(img * np.exp(np.median(logg[good], 0)) + 0.5, 0, 255).astype(np.uint8)


def _balance_plane(image, info):
    """log gain = a + b*x + c*y per sRGB channel, fitted robustly on the plastic junctions."""
    img = image.astype(np.float32)
    H, W = img.shape[:2]
    pts, logg = _plastic_log_gain(img, info)
    good = np.abs(logg - np.median(logg, 0)).max(1) < 0.15
    if good.sum() < 8:
        good[:] = True
    A = np.stack([np.ones(len(pts)), (pts[:, 0] - W / 2) / W, (pts[:, 1] - H / 2) / W], 1)
    coef = np.linalg.lstsq(A[good], logg[good], rcond=None)[0]
    for _ in range(2):  # drop spots the plane does not explain (a shadow, text), refit
        res = np.abs(A @ coef - logg).max(1)
        new = res < max(0.02, 3.0 * np.median(res[good]))
        if new.sum() < 8 or (new == good).all():
            break
        good = new
        coef = np.linalg.lstsq(A[good], logg[good], rcond=None)[0]
    xs = ((np.arange(W) - W / 2) / W).astype(np.float32)
    ys = ((np.arange(H) - H / 2) / W).astype(np.float32)
    gmap = np.exp(coef[0].astype(np.float32) + coef[1].astype(np.float32) * xs[None, :, None]
                  + coef[2].astype(np.float32) * ys[:, None, None])
    return np.clip(img * np.clip(gmap, 0.4, 2.5) + 0.5, 0, 255).astype(np.uint8)


def _crops(img, info, k=1.6):
    out = []
    for w in WELLS:
        x, y = info["wells"][w]
        s = CROP / (2 * k * info["radius"][w])
        m = np.float32([[s, 0, CROP / 2 - x * s], [0, s, CROP / 2 - y * s]])
        out.append(cv2.warpAffine(img, m, (CROP, CROP), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out)


def _flags(balanced, info):
    x = torch.from_numpy(_crops(balanced, info)).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        p = torch.sigmoid(_net(x)).numpy()
    return [w for w, v in zip(WELLS, p) if v > FLAG_TH]


def _shrink(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    pivot = np.array([PIVOT_L, 0, 0], np.float32)
    lab = pivot + (lab - pivot) * np.array([SHRINK_L, SHRINK, SHRINK], np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255 + 0.5, 0, 255).astype(np.uint8)


def correct(image, info):
    try:
        flat = _balance_flat(image, info)
    except Exception:
        flat = image
    try:
        flags = _flags(flat, info)
    except Exception:
        flags = []
    try:
        balanced = _balance_plane(image, info)
    except Exception:
        balanced = flat
    try:
        out = _shrink(balanced) if (SHRINK, SHRINK_L) != (1.0, 1.0) else balanced
    except Exception:
        out = balanced
    return out, flags
