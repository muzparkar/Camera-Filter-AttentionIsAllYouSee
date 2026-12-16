import numpy as np, cv2
S = 40
def junctions(wells):
    pts = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            pts.append(np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0))
    return np.array(pts)
def balance(image, info, h=3):
    img = image.astype(np.float32)
    vals = np.array([np.median(img[y-h:y+h+1, x-h:x+h+1].reshape(-1, 3), 0) for x, y in junctions(info["wells"]).astype(int)])
    logg = np.log(np.array(info["plastic"], np.float32) / np.maximum(vals, 1))
    med = np.median(logg, 0); good = np.abs(logg - med).max(1) < 0.15
    if good.sum() < 5: good[:] = True
    g = np.exp(np.median(logg[good], 0))
    return np.clip(img * g + 0.5, 0, 255).astype(np.uint8), g
def crops(img, info, k=1.6):
    out = []
    H, W = img.shape[:2]
    for w in sorted(info["wells"], key=lambda s: (s[0], int(s[1:]))):
        x, y = info["wells"][w]; r = info["radius"][w]; h = k * r
        M = np.float32([[S / (2 * h), 0, S / 2 - x * S / (2 * h)], [0, S / (2 * h), S / 2 - y * S / (2 * h)]])
        out.append(cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out)
