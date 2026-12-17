"""Does the camera, through a filter, rank the exact target recipe closest to the reference?

This is the failure from the problem statement: CEID made the exact target recipe, the camera said it was wrong, and
wrong recipes scored better. For each production run this script reads every trial through the filter, measures its
distance to the reference (median of the reference wells, as the scorer does for Match), sorts the trials, and shows
where the exact target recipe lands. It should be first, with a clear gap to the next one.

    python rank_trials.py sdl_filter_v4.2.zip                       # photos as they are
    python rank_trials.py sdl_filter_v4.2.zip --hard --seed 871443  # with the leaderboard's light and anomalies
    SHRINK_L=0.2 python rank_trials.py sdl_filter_v4.2.zip --hard --seed 871443
    python rank_trials.py none                                      # the raw camera, for comparison

Run from the repo root (next to scoring.py and data/).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.getcwd()
sys.path.insert(0, HERE)
from scoring import WELLS, add_anomalies, delta_e, info_for, load_filter, new_light, read_wells  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filter", help="filter .py / .zip / folder, or 'none' for the raw camera")
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--top", type=int, default=8, help="trials to list per run")
    args = ap.parse_args()

    correct = None if args.filter == "none" else load_filter(args.filter)
    index = json.load(open(os.path.join(args.data, "index.json"), encoding="utf-8"))
    liquids, plastic = index["liquids"], index["plastic_rgb"]
    photos = sorted(index["photos"], key=lambda p: (p["set"], p["time"], p["file"]))  # same order as the scorer

    readings = {}  # (set, liquid) -> list of RGB readings
    todo = [n for n, p in enumerate(photos) if index["sets"][p["set"]]["kind"] == "production"]
    for k, n in enumerate(todo):
        photo = photos[n]
        image = np.asarray(Image.open(os.path.join(args.data, photo["file"])).convert("RGB"))
        wells = {w: tuple(photo["wells"][w]) for w in WELLS}
        shown, hit = image, set()
        if args.hard:
            rng = np.random.default_rng([args.seed] + [ord(ch) for ch in photo["id"]])
            shown = new_light(shown, rng)
            shown, hit = add_anomalies(shown, wells, photo["radius"], np.random.default_rng([args.seed, n]))
        hit |= set(photo.get("anomalies", []))
        out = shown
        if correct is not None:
            out = correct(shown.copy(), info_for(photo, plastic))
            out = out[0] if isinstance(out, tuple) else out
        filled = {w: wells[w] for w, lid in photo["liquids"].items() if w not in hit}
        for w, rgb in read_wells(out, filled, photo["radius"]).items():
            readings.setdefault((photo["set"], photo["liquids"][w]), []).append(rgb)
        print(f"\r  {k + 1}/{len(todo)} photos", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    print(f"filter {args.filter}   hard={args.hard}   seed={args.seed}   SHRINK_L={os.environ.get('SHRINK_L', 'default')}")
    for set_name, meta in index["sets"].items():
        if meta["kind"] != "production":
            continue
        colour = meta["colour"]
        ref = readings.get((set_name, f"{colour}:reference"))
        if not ref:
            continue
        centre = np.median(ref, axis=0)
        rows = []
        for (s, lid), rs in readings.items():
            if s != set_name or lid.endswith(":reference"):
                continue
            d = float(np.median([delta_e(centre, r) for r in rs]))
            rows.append((d, lid, bool(liquids.get(lid, {}).get("is_target_recipe")), liquids.get(lid, {}).get("recipe")))
        rows.sort()
        rank = next((i + 1 for i, r in enumerate(rows) if r[2]), None)
        target_d = next((r[0] for r in rows if r[2]), float("nan"))
        best_wrong = next((r[0] for r in rows if not r[2]), float("nan"))
        verdict = "OK, target closest" if rank == 1 else f"PROBLEM, target ranked {rank}"
        print(f"\n{set_name}: target {target_d:.2f} dE00, closest wrong recipe {best_wrong:.2f}  "
              f"(gap {best_wrong - target_d:+.2f})  -> {verdict}")
        for d, lid, is_t, recipe in rows[:args.top]:
            print(f"   {'>>' if is_t else '  '} {d:6.2f}  {lid:22s} recipe RYBW {recipe}")


if __name__ == "__main__":
    main()
