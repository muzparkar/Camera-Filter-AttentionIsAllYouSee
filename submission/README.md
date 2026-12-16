# SDL filter

`filter.py` + `anomaly.pt` (zip both and upload).

1. **Light**: read the bare plastic at the 15 junctions between wells, drop disagreeing spots, apply one sRGB gain per channel so the plastic matches `info["plastic"]`.
2. **Colour**: in CIELAB, compress lightness towards L=70 (`SHRINK_L=0.2`) and scale chroma by `SHRINK=1.1`. Most lighting/settling drift is in L; chroma keeps recipes apart (Kept ≈ 87 %).
3. **Flags**: a small CNN (`anomaly.pt`, ~0.5 MB, PyTorch CPU) classifies a 40×40 crop around each well as spoiled (glare, shadow, smudge, text, pipette tip, hand). Trained on the challenge photos with the scorer's own `new_light` / `add_anomalies` augmentations (seeds disjoint from evaluation).

Run: `python evaluate.py submission --hard` or `python evaluate.py sdl_filter.zip --hard`.
