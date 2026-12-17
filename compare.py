"""Compare two liquids before and after a filter: their colours, the dE00 between them, and a picture.

    python compare.py submission_v4 production_blue trial-01 trial-24
    python compare.py submission_v4 production_blue trial-01 trial-24 --hard --seed 871443
    python compare.py submission_v4 production_blue reference trial-24
    python compare.py submission_v4 stability_blue A1 A6

Each liquid is read from its first capture (all its frames), as Stable does; several wells of one liquid (the reference)
are pooled with a median, as Match does. Light and anomalies (--hard) are exactly those of evaluate.py for that seed.
The picture goes to compare_out/<set>_<A>_vs_<B>.png.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scoring import WELLS, _lab, add_anomalies, apply, delta_e, info_for, load_filter, new_light, read_wells  # noqa: E402


def lch(rgb):
    L, a, b = _lab(rgb)
    return L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360


def read_liquid(correct, folder, index, photos, set_name, name, hard, seed):
    ids = {lid for p in photos if p["set"] == set_name for lid in p["liquids"].values()}
    matches = sorted(lid for lid in ids if lid == name or lid.split(":", 1)[1] == name)
    if len(matches) != 1:
        sys.exit(f"'{name}' in {set_name}: " + (f"ambiguous {matches}" if matches else f"not found; one of {sorted(ids)}"))
    lid = matches[0]
    mine = [(n, p) for n, p in enumerate(photos) if p["set"] == set_name and lid in p["liquids"].values()]
    capture = min(mine, key=lambda np_: (np_[1]["time"], np_[1]["file"]))[1]["id"]
    before, after, frames = [], [], []
    for n, p in mine:
        if p["id"] != capture:
            continue
        image = np.asarray(Image.open(os.path.join(folder, p["file"])).convert("RGB"))
        wells = {w: tuple(p["wells"][w]) for w in WELLS}
        shown, hit = image, set()
        if hard:  # the same draws as scoring.score
            shown = new_light(shown, np.random.default_rng([seed] + [ord(ch) for ch in p["id"]]))
            shown, hit = add_anomalies(shown, wells, p["radius"], np.random.default_rng([seed, n]))
        corrected, _ = apply(correct, shown, info_for(p, index["plastic_rgb"]))
        hit |= set(p.get("anomalies", []))
        mine_wells = [w for w, l in p["liquids"].items() if l == lid]
        skipped = [w for w in mine_wells if w in hit]
        if skipped:
            print(f"  note: {p['file']} well(s) {skipped} spoiled, left out", file=sys.stderr)
        use = {w: wells[w] for w in mine_wells if w not in hit}
        before += list(read_wells(shown, use, p["radius"]).values())
        after += list(read_wells(corrected, use, p["radius"]).values())
        frames.append((p, shown, corrected, mine_wells))
    if not before:
        sys.exit(f"{lid}: every reading of its first capture is spoiled")
    return {"id": lid, "capture": capture, "n": len(before), "before": np.median(before, 0), "after": np.median(after, 0),
            "frame": frames[0]}


def panel(liq, scale=0.5):
    p, shown, corrected, wells = liq["frame"]
    out = []
    for img in (shown, corrected):
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        for w in wells:
            x, y = p["wells"][w]
            r = p["radius"]
            d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 0, 255), width=4)
        out.append(im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS))
    return out, p["file"]


def picture(a, b, de_before, de_after, path):
    (a0, a1), fa = panel(a)
    (b0, b1), fb = panel(b)
    w, h, label, sw = a0.width, a0.height, 22, 120
    canvas = Image.new("RGB", (2 * w, 2 * (h + label) + sw + 2 * label), "white")
    d = ImageDraw.Draw(canvas)
    for row, (left, right, liq, f) in enumerate([(a0, a1, a, fa), (b0, b1, b, fb)]):
        y = row * (h + label)
        d.text((6, y + 5), f"{liq['id']}  input  ({f})", fill="black")
        d.text((w + 6, y + 5), f"{liq['id']}  filtered", fill="black")
        canvas.paste(left, (0, y + label))
        canvas.paste(right, (w, y + label))
    y = 2 * (h + label)
    d.text((6, y + 5), f"input: {a['id']} | {b['id']}   dE00 {de_before:.2f}", fill="black")
    d.text((w + 6, y + 5), f"filtered: {a['id']} | {b['id']}   dE00 {de_after:.2f}", fill="black")
    for col, key in enumerate(("before", "after")):
        for k, liq in enumerate((a, b)):
            x0 = col * w + k * w // 2
            d.rectangle([x0, y + label, x0 + w // 2 - 1, y + label + sw], fill=tuple(int(round(v)) for v in liq[key]))
    d.text((6, y + label + sw + 5), "magenta circles: the wells read (median inside the circle, like the scorer)", fill="black")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filter")
    ap.add_argument("set")
    ap.add_argument("a", help="liquid, e.g. trial-01, reference, or A6 in a stability set")
    ap.add_argument("b")
    ap.add_argument("--hard", action="store_true", help="the leaderboard's new light and planted anomalies")
    ap.add_argument("--seed", type=int, default=871443)
    ap.add_argument("--out", default=os.path.join(HERE, "compare_out"))
    args = ap.parse_args()

    folder = os.path.join(HERE, "data")
    index = json.load(open(os.path.join(folder, "index.json"), encoding="utf-8"))
    if args.set not in index["sets"]:
        sys.exit(f"unknown set {args.set}; one of {list(index['sets'])}")
    photos = sorted(index["photos"], key=lambda p: (p["set"], p["time"], p["file"]))  # the scorer's order
    correct = load_filter(args.filter)
    a, b = (read_liquid(correct, folder, index, photos, args.set, x, args.hard, args.seed) for x in (args.a, args.b))

    print(f"Filter: {args.filter}   set {args.set}" + (f"   (new light and anomalies, seed {args.seed})" if args.hard else ""))
    for liq in (a, b):
        recipe = index["liquids"].get(liq["id"], {}).get("recipe")
        print(f"  {liq['id']:22s} capture {liq['capture']}  ({liq['n']} readings)" + (f"  recipe R,Y,B,W {recipe}" if recipe else ""))
        for key in ("before", "after"):
            L, C, h = lch(liq[key])
            rgb = ", ".join(f"{v:5.1f}" for v in liq[key])
            print(f"      {'input' if key == 'before' else 'filtered':9s} RGB ({rgb})   L {L:5.1f}  C {C:5.1f}  h {h:5.1f}")
    de_before, de_after = delta_e(a["before"], b["before"]), delta_e(a["after"], b["after"])
    print(f"  dE00 {a['id']} vs {b['id']}:  input {de_before:.2f}  ->  filtered {de_after:.2f}")
    path = os.path.join(args.out, f"{args.set}_{args.a}_vs_{args.b}{'_hard' if args.hard else ''}.png")
    picture(a, b, de_before, de_after, path)
    print(f"  picture: {path}")


if __name__ == "__main__":
    main()
