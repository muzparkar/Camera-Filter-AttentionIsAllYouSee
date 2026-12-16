import json, os, sys, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from scoring import new_light, add_anomalies, WELLS
from PIL import Image
from feat import crops, balance
D = REPO + "/data/"
idx = json.load(open(D + "index.json"))
photos = sorted(idx["photos"], key=lambda p: (p["set"], p["time"], p["file"]))
def job(a):
    n, seed, rate = a
    p = photos[n]
    img = np.asarray(Image.open(D + p["file"]).convert("RGB"))
    wells = {w: tuple(p["wells"][w]) for w in WELLS}
    rng = np.random.default_rng([seed] + [ord(c) for c in p["id"]])
    img = new_light(img, rng)
    img, hit = add_anomalies(img, wells, p["radius"], np.random.default_rng([seed, n, 7]), rate=rate)
    hit |= set(p.get("anomalies", []))
    info = {"wells": {w: list(map(int, xy)) for w, xy in p["wells"].items()}, "radius": {w: int(p["radius"]) for w in WELLS}, "plastic": idx["plastic_rgb"]}
    X = crops(balance(img, info)[0], info)
    y = np.array([w in hit for w in WELLS], np.uint8)
    return X, y, np.full(24, n)
if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1].split(",")]; rate = float(sys.argv[2]); out = sys.argv[3]
    jobs = [(n, s, rate) for s in seeds for n in range(len(photos))]
    with Pool(8) as pool: res = pool.map(job, jobs, chunksize=8)
    X = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res]); g = np.concatenate([r[2] for r in res])
    np.savez_compressed(out, X=X, y=y, g=g); print(X.shape, y.mean())
