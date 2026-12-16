# How our SDL filter works, step by step

This document explains the filter in [submission/](submission/) (the same files are zipped in `sdl_filter.zip`):
what problem it solves, what each stage does, why we made each choice, and **which knobs (hyperparameters) you can
tune at every stage**.

Scores to keep in mind:

| Filter | Plain photos | `--hard` (like the leaderboard) | Real leaderboard |
|---|---|---|---|
| Camera as is | 9.2 | ~14 | 14.4 |
| Starter filter | 7.2 | ~7.6–8.6 | 9.8 |
| **Ours** | **2.99** | **3.2–4.0** (3.73 with seed 777) | **≈ 3.84** |

---

## 0. The problem in plain words

- A robot mixes paint in a plate with **24 wells** (4 rows A–D × 6 columns 1–6).
- A phone camera takes a photo of the plate. The **colour of each well** is read and given to an optimiser, which
  decides the next recipe.
- When the **light changes** (a lamp, time of day) or something **covers a well** (a hand, glare, a pipette tip), the
  colour reading is wrong and the optimiser is fooled.

Our job: write `correct(image, info)` that

1. fixes the photo so **the same liquid always reads the same colour**,
2. **keeps different liquids different**,
3. **names the spoiled wells** (the ones we should not trust).

The filter receives:

```python
image  # 720 x 1280 x 3 uint8 RGB photo
info = {
  "wells":   {"A1": [x, y], ...},   # centre of each well in pixels
  "radius":  {"A1": r, ...},        # radius of the circle the scorer reads
  "plastic": [226, 222, 216],       # colour of the white plate plastic in GOOD light
}
```

and returns `(corrected_image, ["C2", ...])`: the corrected photo plus the list of wells we don't trust.

---

## 1. How we are scored (you need this to understand every decision)

### 1.1 Colour distance: Lab and ΔE00

RGB is not how humans see colour differences. The scorer converts RGB to **CIELAB (Lab)**:

- **L** = lightness (0 = black, 100 = white)
- **a** = green (−) ↔ red (+)
- **b** = blue (−) ↔ yellow (+)
- **Chroma** = √(a² + b²) = how saturated/colourful it is (0 = grey)

The distance between two colours is **ΔE00 (CIEDE2000)**. Rough feeling: below 1 you can't see it, 2–3 you can see it
side by side.

Each well is read as the **median colour inside its circle** after our filter.

### 1.2 The four parts of the score

| Part | Question it asks | Good value |
|---|---|---|
| **Match** | The exact target recipe made during production vs. the reference wells measured before. Same paint, should read the same. | low (≈1–2 is excellent) |
| **Stable** | The same liquid photographed later (up to 10 min / 24 h). 95th percentile of the change. | low |
| **Kept** | Ratio: (distance between *different* recipes after the filter) / (same distance before). Only pairs that were > 5 ΔE00 apart count. | **must be ≥ 85 %** |
| **Flags** | F1 score of the wells we name as spoiled. | 1.0 |

```
Score = Match + Stable/2 + 20 × max(0, 0.85 − Kept) + 2 × (1 − Flags F1)      (lower is better)
```

Things this formula tells us:

- **Flags is worth 2 full points.** The starter gets F1 ≈ 0, so it pays almost +2. Getting F1 = 1 is the biggest single win.
- **Kept is a cliff.** Above 85 % it costs nothing; every 1 % below costs 0.2 points. So we can "spend" Kept down to
  ~86–87 % to reduce Match and Stable, but must not fall below 85 %.
- A filter that paints everything one colour gets Match = Stable = 0 but Kept = 0 → +17 points. So we can't just flatten.

Our `--hard` result (seed 777): `2.17 + 3.11/2 + 0 + 0 = 3.73`.

---

## 2. The whole pipeline at a glance

```
photo ──► [Stage 1] white balance using the plate plastic ──► balanced photo
                                                         │
                       ┌─────────────────────────────────┤
                       ▼                                 ▼
      [Stage 3] CNN looks at each well          [Stage 2] Lab "shrink":
      → list of spoiled wells                   squeeze lightness, boost chroma
                       │                                 │
                       └──────────────► return (corrected photo, flags)
```

All of it lives in [submission/filter.py](submission/filter.py) (~100 lines). The CNN weights are in
`submission/anomaly.pt` (~0.5 MB). It runs in ~0.1–0.2 s per photo on a CPU (limit: 10 s).

---

## 3. Stage 1 — Light correction (white balance with the plastic)

Code: `_junctions()` and `_balance()` in [submission/filter.py](submission/filter.py).

### 3.1 The idea

The plate plastic is white and **never changes**. We know what it looks like in good light (`info["plastic"]`).
If, in this photo, the plastic looks e.g. 10 % too blue and 5 % too dark, the lamp is to blame, so we undo that on the
whole photo. This is the same idea as a grey card in photography.

### 3.2 Where we read the plastic: the 15 junctions

Between every 2×2 group of wells there is a spot of bare plastic. Its position = the average of the 4 well centres.
With 4 rows and 6 columns that gives 3 × 5 = **15 junctions**.

```
A1  A2  A3 ...
  ×   ×        × = junction (mean of the 4 surrounding well centres)
B1  B2  B3 ...
```

At each junction we take a **7×7 pixel patch** (`h = 3` → from −3 to +3) and its **median** RGB. The median ignores
a few odd pixels (noise, a speck of dust).

### 3.3 From plastic readings to a correction gain

For each junction `k` and channel `c` (R, G, B):

```
log_gain[k, c] = log( plastic_good[c] / plastic_seen[k, c] )
```

We work in **log** because light acts by multiplication (a lamp twice as bright doubles every value), and logs
turn that into simple differences that can be averaged and compared fairly.

### 3.4 Throwing away bad junctions (outlier rejection)

Some junctions are not clean plastic in a given photo: the camera app's text watermark, a hand, a shadow. So:

1. Compute the median log-gain over all 15 junctions (a robust "typical" value).
2. A junction is **good** if all three of its channels are within **0.15** of that median (≈ ±16 % in gain).
3. If fewer than **5** junctions are good, something is very wrong → use all 15 anyway (fallback).
4. Final gain per channel = `exp(median of the good junctions)`.

Then every pixel is multiplied: `balanced = clip(image × gain)`. That's **one gain per colour channel** for the
whole photo (a "diagonal" or von Kries correction).

### 3.5 What we tried and rejected (from yesterday's experiments)

| Variant | Plain score* | Verdict |
|---|---|---|
| Gain in sRGB (gamma) values — **used** | 6.94 | best |
| Gain in linear light (de-gamma first) | 7.27 | worse |
| Fit a light *plane* (gradient across the plate) | 7.61 | worse: overfits noisy junctions |
| Use the white ring around each well as reference | 11.0 | much worse: the ring is tinted by the paint |

\* Before stages 2 and 3 were added, so the numbers are higher than the final ones. Only the comparison matters.

### 3.6 Hyperparameters of Stage 1

| Knob | Where | Value | What it does / how to tune |
|---|---|---|---|
| `h` | `_balance(..., h=3)` | 3 (7×7 patch) | Bigger = less noise but more risk of touching a well's edge. Try 2–5. |
| outlier threshold | `< 0.15` in `_balance` | 0.15 | Smaller = stricter (rejects more junctions). Too small and you reject real light gradients; too large and text/hand junctions leak in. Try 0.08–0.25. |
| min good junctions | `good.sum() < 5` | 5 | Fallback trigger. Rarely matters. |
| reference colour | `info["plastic"]` | given | Fixed by the organisers; don't change. |
| one gain vs plane | — | one gain | You could re-try a plane fit with stronger robust fitting (the starter has a `GRADIENT` version), but it lost here. |

---

## 4. Stage 2 — Colour "shrink" in Lab (the biggest Match/Stable gain)

Code: `_shrink()` in [submission/filter.py](submission/filter.py).

### 4.1 The observation

After white balance, we looked at what the remaining errors were made of. **Most of the leftover error was in
lightness (L)**, not in hue/colourfulness. Reasons: light falling unevenly on the plate, the gamma/contrast
changes the leaderboard adds, paint settling in the well (it gets a bit lighter/darker over minutes).

Meanwhile, **different recipes differ a lot in chroma/hue** (a, b), e.g. more red vs more yellow paint.

### 4.2 The transform

Convert the balanced photo to Lab, then pull every pixel towards a fixed grey point (the **pivot**):

```
pivot = (L = 70, a = 0, b = 0)

L_new = 70 + (L − 70) × SHRINK_L        # SHRINK_L = 0.2  → keep only 20 % of lightness differences
a_new =  0 +  a       × SHRINK          # SHRINK   = 1.1  → make colours 10 % more saturated
b_new =  0 +  b       × SHRINK
```

then convert back to RGB.

What this does to the score:

- **Match and Stable drop a lot**: an error of 5 L-units becomes 1 L-unit. Since that was most of the error,
  ΔE00 goes down.
- **Kept drops** (because recipe differences in L also shrink), **but** boosting chroma by 1.1 pushes the a/b
  differences up and brings Kept back to **≈ 87 %**, safely above the 85 % cliff.

Why a pivot of 70? Most well colours sit around L ≈ 60–80. Shrinking towards the middle of that range keeps colours
from being pushed to pure black/white where RGB clips.

### 4.3 The sweep we did (all with the CNN flags on, `--hard` seeds 1–2)

| SHRINK (chroma) | SHRINK_L (lightness) | Plain | Hard 1 | Hard 2 | Kept | Note |
|---|---|---|---|---|---|---|
| 0.85 | 0.85 | 4.32 | 5.27 | 6.02 | 94 % | shrinking everything equally |
| 0.85 | 0.5 | 3.47 | 4.38 | 4.71 | 84 % | just below the cliff |
| 0.85 | 0.3 | 3.79 | 5.03 | 4.68 | 79 % | too low Kept → penalty |
| 1.0 | 0.4 | 3.39 | 4.14 | 3.97 | 87 % | |
| 1.0 | 0.2 | 3.22 | 4.18 | 3.88 | 83 % | |
| **1.1** | **0.2** | **2.99** | **3.87** | **3.70** | **87 %** | **chosen** |
| 1.15 | 0.15 | 3.04 | 4.01 | 3.67 | 88 % | about the same |
| 1.2 | 0.0 | 2.92 | 3.91 | 3.53 | 90 % | slightly better score but throws away *all* lightness |
| 1.25 | 0.1 | 3.12 | 4.20 | 3.69 | 92 % | |

The pattern: **lower SHRINK_L lowers Match/Stable, higher SHRINK raises Kept**. The best area is SHRINK ≈ 1.1–1.2
with SHRINK_L ≈ 0–0.2.

**Why we did not pick SHRINK_L = 0** even though it scored a hair better: it makes the filter completely blind to
lightness. In the final live test with *new recipes*, two paints that differ mainly in how much **white** they contain
(lighter vs darker, same hue) would look identical to the optimiser. 0.2 keeps a little of that information.
This is the main **risk** of our approach: it is tuned to the score; keep it in mind for the live final.

### 4.4 Hyperparameters of Stage 2

All three can be changed from the shell without editing code (environment variables):

| Knob | Default | Effect | Suggested range |
|---|---|---|---|
| `SHRINK_L` | 0.2 | Fraction of lightness differences kept. Lower → better Match/Stable, lower Kept, less lightness info. | 0.0–0.5 |
| `SHRINK` | 1.1 | Chroma multiplier. Higher → higher Kept (lets you lower `SHRINK_L`), but too high exaggerates noise in a/b and can clip saturated colours. | 1.0–1.3 |
| `PIVOT_L` | 70 | Lightness everything is squeezed towards. | 55–80 |

Rule of thumb: **watch Kept**. Keep it at ~86–88 %; 85 % is the cliff and the leaderboard photos differ a little, so
leave a margin.

```bash
SHRINK=1.15 SHRINK_L=0.15 python evaluate.py submission --hard --seed 1
```

---

## 5. Stage 3 — Spoiled-well detection with a small CNN (worth 2 points)

Code: `Net`, `_crops()`, `_flags()` in [submission/filter.py](submission/filter.py); training code in
[training/](training/).

### 5.1 Why a CNN and not hand-made rules

The starter tries rules ("too many pixels disagree", "nearby plastic looks wrong"). It got **F1 ≈ 0.01–0.14**. Anomalies
come in many shapes (glare, shadow, smudge, yellow text, pipette tip, a real hand) and paint colours vary a lot,
so rules either miss things or flag clean wells. A small CNN learns this easily.

### 5.2 The input: one 40×40 crop per well

For each of the 24 wells we cut a square around its centre from the **balanced** image (after Stage 1, so the light
is already normalised):

- The square spans **1.6 × radius** on each side of the centre (`k = 1.6`), i.e. the well plus a ring of plastic
  around it. Shadows and hands often show up on the plastic around the well first, so this context helps.
- It is resized to **40×40** pixels (`CROP = 40`) with `cv2.warpAffine` (`INTER_AREA` = good-quality shrinking).
- Pixel values are divided by 255 → range 0–1.

So each photo gives a batch of **24 images of shape 3×40×40**.

### 5.3 The network

```
Input 3×40×40
 Conv3×3(3→24)  + BatchNorm + ReLU
 Conv3×3(24→24) + BatchNorm + ReLU
 MaxPool 2      → 24×20×20
 Conv3×3(24→48) + BN + ReLU
 Conv3×3(48→48) + BN + ReLU
 MaxPool 2      → 48×10×10
 Conv3×3(48→64) + BN + ReLU
 MaxPool 2      → 64×5×5
 Conv3×3(64→96) + BN + ReLU
 Global average pool → 96
 Linear(96 → 1)  → one number (logit)
sigmoid(logit) = probability "this well is spoiled"
```

About 120 k parameters (~0.5 MB). Small on purpose: fast on CPU, and the task is simple.

A well is flagged if `probability > FLAG_TH` (0.5).

### 5.4 Where the training data comes from (the key trick)

We don't have thousands of hand-labelled spoiled wells. But the scorer's own code ([scoring.py](scoring.py)) contains
the two functions the leaderboard uses to make photos harder:

- `new_light()`: random colour balance, brightness, gamma, gradient, JPEG re-compression,
- `add_anomalies()`: draws glare, shadow, smudge, text or a pipette tip over random wells **and tells us which ones**.

So [training/gen.py](training/gen.py) takes each of the 435 photos in `data/`, applies these with many random seeds,
balances it with Stage 1, cuts the 24 crops and stores the label (1 = spoiled, 0 = clean). The real anomalies already
marked in `data/index.json` (e.g. a real hand) are also labelled 1.

| Set | Seeds | Anomaly rate | Crops |
|---|---|---|---|
| train | 101–108 (8 seeds) | 0.12 (twice the scorer's 0.06, to see more positives) | 435 × 8 × 24 ≈ 83 500 |
| validation | 201–202 | 0.06 (same as the scorer) | ≈ 20 900 |

Different seeds = different random light and anomaly placements, so validation is a fair check.

### 5.5 Training settings ([training/train.py](training/train.py))

| Setting | Value |
|---|---|
| Loss | `BCEWithLogitsLoss` (binary cross-entropy) |
| Optimiser | AdamW, lr 2e-3, weight decay 1e-4 |
| LR schedule | OneCycle, max lr 3e-3 |
| Epochs / batch | 8 / 256 |
| Augmentation | random horizontal + vertical flips, random per-channel brightness × 0.9–1.1 |
| Model selection | after each epoch, best F1 over thresholds 0.10–0.90 on validation |

Validation F1 per epoch from yesterday: 0.975 → 0.982 → 0.993 → 0.997 → **1.000** (epochs 5–8). At the end F1 = 1.0
for every threshold from about 0.35 to 0.90, so 0.5 sits safely in the middle.

On `--hard` the filter gets **Flags F1 = 1.00** (659 spoiled wells, all found, no false alarms) → the 2-point penalty
disappears.

**Honest caveat:** the CNN learned the anomalies *as `add_anomalies` draws them*. That's exactly what the leaderboard
uses, so it scores perfectly there. Real-life anomalies in the live final (a different hand, a reflection, bubbles)
may look different. More varied training data would make it more robust (see section 8).

### 5.6 Hyperparameters of Stage 3

**At run time** (no retraining needed):

| Knob | Default | Effect |
|---|---|---|
| `FLAG_TH` (env var) | 0.5 | Lower → flags more wells (higher recall, more false alarms). Higher → fewer flags. |

**Crop geometry** (must be the same in `training/feat.py` and `submission/filter.py`, then retrain):

| Knob | Default | Effect |
|---|---|---|
| `CROP` / `S` | 40 | Crop size in pixels. Bigger = more detail, slower. |
| `k` | 1.6 | How much context around the well (in radii). 1.2 = almost only the well; 2.0 = includes neighbours. |

**Data generation** ([training/gen.py](training/gen.py), command-line arguments):

| Knob | Default | Effect |
|---|---|---|
| training seeds | 101–108 | More seeds = more varied data (≈ 30 MB of `.npz` per seed). |
| anomaly rate | 0.12 | Fraction of wells spoiled. Higher = more positives, but less like the test. |

**Training** ([training/train.py](training/train.py)):

| Knob | Default | Effect |
|---|---|---|
| epochs `E` | 8 | Already reaches F1 = 1.0 by epoch 5. |
| lr / max lr | 2e-3 / 3e-3 | Standard for AdamW on a small CNN. |
| weight decay | 1e-4 | Regularisation. |
| batch | 256 | |
| channels | 24-48-64-96 | Width of the network. Smaller → faster; bigger is not needed. |
| augmentation | flips + brightness | Add rotations, blur, colour jitter, random erasing for robustness. |

---

## 6. Putting it together: `correct()`

```python
def correct(image, info):
    balanced = _balance(image, info)      # Stage 1  (falls back to the raw image on error)
    flags    = _flags(balanced, info)     # Stage 3  (falls back to [] on error)
    out      = _shrink(balanced)          # Stage 2  (falls back to the balanced image on error)
    return out, flags
```

Each stage is wrapped in `try/except` so one problem never crashes the whole submission (a crash on the leaderboard
would be much worse than a slightly worse photo). Note the CNN looks at the **balanced** image, not the shrunk one,
because that is what it was trained on.

`torch.set_num_threads(2)` keeps CPU use polite on the shared server.

---

## 7. How to run, tune and retrain

Install (once): `pip install -r requirements-leaderboard.txt` (Python 3.12; your previous virtual environment is in
`../SDL-Filter-Challenge/.venv`).

**Evaluate:**

```bash
python evaluate.py submission                     # plain photos          → 2.99
python evaluate.py submission --hard --seed 777   # like the leaderboard  → 3.73
python evaluate.py sdl_filter.zip --hard          # the exact file you upload (random seed each run)
```

Always compare settings on **several fixed seeds** (e.g. 1, 2, 3); one seed can be lucky or unlucky by ±0.4.

**Tune without editing code:**

```bash
SHRINK=1.2 SHRINK_L=0.1 PIVOT_L=65 FLAG_TH=0.4 python evaluate.py submission --hard --seed 1
```

When you find better values, change the defaults at the top of [submission/filter.py](submission/filter.py) (the
leaderboard doesn't see your environment variables), then rebuild the zip:

```bash
cd submission && zip ../sdl_filter.zip filter.py anomaly.pt && cd ..
```

**Retrain the CNN** (≈ 30 min on a laptop; needs ~350 MB of disk for the `.npz` files, which are git-ignored):

```bash
cd training
python gen.py 101,102,103,104,105,106,107,108 0.12 train.npz
python gen.py 201,202 0.06 val.npz
python train.py                     # writes training/anomaly.pt (and anomaly.onnx)
cp anomaly.pt ../submission/anomaly.pt
```

---

## 8. Ideas if you want to push further

1. **Make the CNN robust to real anomalies:** add your own anomaly drawings (random polygons for hands, bright
   streaks, bubbles), more augmentation, and the real anomalous wells from the data with higher weight.
2. **Per-well light correction:** use the 4 junctions around each well instead of one global gain, but robustly
   (the plane fit failed because of noisy junctions; try median of the nearest good junctions).
3. **Smarter colour transform:** instead of fixed shrink factors, learn a small mapping (e.g. a 3×3 matrix or a tiny
   MLP in Lab) that minimises Match + Stable subject to Kept ≥ 0.86, using the reference wells and repeated photos.
4. **Ignore glare/shadow pixels inside a well** before the scorer's median (repaint the well with its robust colour,
   as the starter's `PAINT` option does). Spoiled wells are excluded anyway, but partially affected clean wells help.
5. **For the live final:** consider raising `SHRINK_L` (e.g. 0.4) so lighter/darker recipes stay distinguishable;
   the score cost is small (≈ +0.3) and the optimiser gets more truthful information.

---

## 9. Files

| File | What it is |
|---|---|
| [submission/filter.py](submission/filter.py) | The filter (all three stages). |
| `submission/anomaly.pt` | Trained CNN weights. |
| `sdl_filter.zip` | `filter.py` + `anomaly.pt`: **the file to upload**. `sdl_filter/` is the same content unzipped. |
| [training/feat.py](training/feat.py) | Stage 1 balance + crop code used to build training data. |
| [training/gen.py](training/gen.py) | Builds the training/validation crops with the scorer's own light and anomaly generators. |
| [training/train.py](training/train.py) | Trains the CNN and saves `anomaly.pt`. |
| [starter_filter.py](starter_filter.py) | The organisers' starter (modified earlier, **not used** by our submission). |
| [scoring.py](scoring.py), [evaluate.py](evaluate.py) | The official scorer, unchanged. |
