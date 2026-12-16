"""SDL filter: plastic white balance + Lab lightness compression / chroma boost + CNN anomaly flags.

1. Light: the bare plastic at the 15 junctions between wells is read (median of a 7x7 patch); spots that disagree with
   the rest (text, a hand, a shadow) are dropped, and one gain per sRGB channel brings the plastic back to its
   good-light colour.
2. Colour: in Lab, lightness is compressed towards L=70 (SHRINK_L) and chroma is boosted (SHRINK) so that recipe
   differences stay above the 85 % "Kept" line while light and settling noise (mostly in L) shrink.
3. Flags: a small CNN (anomaly.pt) looks at a crop around each well and names the wells covered by glare, a shadow, a
   smudge, text, a pipette tip or a hand.
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SHRINK = float(os.environ.get("SHRINK", 1.1))
SHRINK_L = float(os.environ.get("SHRINK_L", 0.2))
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


def _balance(image, info, h=3):
    img = image.astype(np.float32)
    vals = np.array([np.median(img[y - h:y + h + 1, x - h:x + h + 1].reshape(-1, 3), 0)
                     for x, y in _junctions(info["wells"]).astype(int)])
    logg = np.log(np.array(info["plastic"], np.float32) / np.maximum(vals, 1))
    good = np.abs(logg - np.median(logg, 0)).max(1) < 0.15
    if good.sum() < 5:
        good[:] = True
    gain = np.exp(np.median(logg[good], 0))
    return np.clip(img * gain + 0.5, 0, 255).astype(np.uint8)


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
        balanced = _balance(image, info)
    except Exception:
        balanced = image
    try:
        flags = _flags(balanced, info)
    except Exception:
        flags = []
    try:
        out = _shrink(balanced) if (SHRINK, SHRINK_L) != (1.0, 1.0) else balanced
    except Exception:
        out = balanced
    return out, flags
