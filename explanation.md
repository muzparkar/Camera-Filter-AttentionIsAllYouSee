# How this filter works, from the basics

This document explains the whole solution on the `v3-saturation` branch: what the challenge is, what the data looks like,
how the score is computed, what the filter does step by step, every hyperparameter, how the neural network was trained,
and what was tried and rejected. It assumes you know machine learning and deep learning, but nothing about colour
science, cameras or this lab.

---

## 1. The real-world problem

A **self-driving lab** is a robot that runs experiments on its own and decides what to try next. Here:

1. A pipetting robot (an **Opentrons OT-2**) mixes four paints (**r**ed, **y**ellow, **b**lue and **w**hite/water) in a
   **24-well plate**: a clear plastic tray with 4 rows (A to D) and 6 columns (1 to 6) of small round cups ("wells").
   A recipe is written `[R, Y, B, W]`, in units of 10 parts. For example `[0, 5, 2, 3]` means 0 red, 5 yellow, 2 blue
   and 3 white.
2. A phone camera above the plate takes a photo.
3. An optimiser (called **CEID**) reads the colour of the newest well, compares it with a **target colour**, and picks
   the next recipe to try. This is a black-box optimisation loop: recipe in, measured colour out.

The camera is the weak point. If the room light changes, the same liquid photographs as a different colour, and the
optimiser is fooled. The README's evidence: in all three production runs CEID made **exactly** the target recipe, yet
the camera said it was 3.5 to 7 colour units away from the target, while some wrong recipes looked closer.

**The task:** write a function `correct(image, info)` that takes a photo and returns a corrected photo, so that:

- the same liquid always reads the same colour (whatever the light, the time, or its position on the plate),
- different liquids still read different colours, and
- wells that are spoiled in this photo (a hand, glare, a shadow, text, a pipette tip) are named, so they can be ignored.

---

## 2. Colour basics you need

### 2.1 RGB and sRGB

A photo is a `height × width × 3` array of `uint8` values (0 to 255) for red, green and blue. Camera RGB is stored in
**sRGB**, which is *not* linear in light: the stored value is roughly `(light intensity)^(1/2.2)`. This "gamma" curve
gives more code values to dark tones. "Linear RGB" means undoing that curve so that values are proportional to the
amount of light.

### 2.2 White balance

The colour a camera records = (colour of the light) × (colour of the surface). If the lamp gets a bit yellower, every
pixel gets a bit yellower. The classic fix is **white balance**: find something you know is white or grey, measure how
it looks now, and multiply each channel by a gain that brings it back:

```
gain_c = known_white_c / measured_white_c        (c = R, G, B)
corrected_pixel_c = pixel_c × gain_c
```

Here the "known white" is the **plate plastic**. `info["plastic"] = [226, 222, 216]` is how the white plastic looks
in good light.

### 2.3 CIELAB (Lab)

RGB distances do not match what people see. **CIELAB** is a colour space built so that distances roughly match
perceived differences. It has three axes:

- **L**: lightness, from 0 (black) to 100 (white),
- **a**: green (−) to red (+),
- **b**: blue (−) to yellow (+).

**Chroma** `C = sqrt(a² + b²)` is how saturated (vivid) a colour is. **Hue** is the angle of `(a, b)`. Grey has
`a = b = 0`.

### 2.4 ΔE00 (CIEDE2000)

**ΔE00** is the standard formula for "how different do two colours look", computed in Lab with corrections for how
the eye weighs lightness, chroma and hue. As a guide: below 1 is hard to see, 2 to 3 is visible side by side, and
5 or more is clearly different. All scores in this challenge are in ΔE00 ([scoring.py](./scoring.py), `delta_e`).

---

## 3. The data

Everything is in [data/](./data), described by [data/README.md](./data/README.md) and `data/index.json`.

### 3.1 Photo sets (435 photos, 1280 × 720 JPEG)

| Set | Photos | What it is |
|---|---|---|
| `production_green` | 75 | Real optimisation run. A reference plate (target recipe in 10 wells), then 24 trials chosen by CEID |
| `production_orange` | 69 | Same with orange: 5 reference wells, 21 trials, and one photo of the finished plate |
| `production_blue` | 75 | Same with blue: 4 reference wells, 16 trials, then the plate was washed and 8 more trials went into reused wells |
| `stability_green` | 72 | 24 wells of one green paint, photographed every 20 min for 24 h |
| `stability_orange` | 72 | Same with orange. Only the first 8 h count: after that the paint visibly settles |
| `stability_blue` | 72 | Same with blue. The camera was moved twice (the well positions change) |

Production photos are frames 01, 05 and 10 of a 10-frame burst (a "capture"). The leaderboard uses **other frames** of
the same captures, which you never see.

### 3.2 What `index.json` tells you for each photo

- `wells`: the pixel centre `[x, y]` of each of the 24 wells,
- `radius`: the radius of the circle that is read (41 px in production, 31 px in the blue recording),
- `liquids`: what is in each filled well, e.g. `"B6": "green:trial-12"`. Each liquid has a `recipe` and a flag
  `is_target_recipe`,
- `anomalies`: the wells spoiled in this frame. In the public data this is only one photo: blue trial 6, frame 01,
  where a hand covers 16 wells.

### 3.3 What is wrong with the raw photos

These are measured numbers from the data, not assumptions:

- **The light changes.** In the green run the plastic reads about `(187, 194, 184)` in the reference photo and about
  `(198, 198, 193)` in the trial photos. The plastic didn't change, the light did (4.4 ΔE00).
- **The target recipe looks different.** Green reference wells read about `(85, 167, 7)`, and the same recipe made
  later reads `(102, 174, 9)` up to `(117, 194, 10)`.
- **Orange saturates.** The red channel of orange wells is at 254 to 255: the camera can't record it any brighter, so
  different orange recipes can look alike. No filter can recover information that was clipped.
- **Fresh paint changes for real.** Pigment settles over time, so wells get lighter (about 1 ΔE00 after 4 min, 7 after
  an hour). That is why "same liquid" only spans 10 minutes in production.
- **Reference wells already differ** from each other by 1 to 2.5 ΔE00 (pipetting and position). That is roughly the
  floor for the Match metric.
- **Overnight drift in the 24 h recordings.** In the blue recording, even after balancing on the plastic, the wells
  drift by 2 to 5 ΔE00, **mostly in lightness L** (L moves from −4 to +3.5, a and b move less). This observation is
  the basis of step 2 of the filter.
- **Anomalies.** A hand in one photo, the "using droidcam.app" watermark the camera app burns into every frame, and
  small lamp reflections in every well.

---

## 4. How a filter is scored

The scoring code is [scoring.py](./scoring.py). It is the same locally (`evaluate.py`) and on the leaderboard.

### 4.1 Reading a well

For every well, the scorer takes **the median RGB of all pixels inside the well's circle** in the image your filter
returns. That one RGB value is "the colour of the well". Only pixels inside the circles matter; the rest of the image
is ignored.

### 4.2 The four metrics

| Metric | Exactly what is computed | Good direction |
|---|---|---|
| **Match** | Per colour run: the median ΔE00 between each reading of the exact-target-recipe trial and the median of the reference wells. Averaged over green, orange and blue | Lower |
| **Stable** | For each liquid: its first capture is the baseline; every later reading within the window (10 min in production, the whole recording in stability sets) gives one ΔE00. The 95th percentile per set, averaged over the 6 sets | Lower |
| **Kept** | In every photo, take all pairs of wells with **different** recipes whose raw colours differ by more than 5 ΔE00. Kept = Σ ΔE00 after your filter / Σ ΔE00 before. This stops a filter from cheating by painting everything the same colour | ≥ 0.85 |
| **Flags** | F1 score of the wells you name as spoiled, counted over every well of every photo | Higher |

Spoiled wells are left out of Match and Stable whether you flag them or not.

### 4.3 The formula

```
Score = Match + Stable / 2 + 20 × max(0, 0.85 − Kept) + 2 × (1 − Flags_F1)          lower is better
```

What the terms mean for strategy:

- Flags is worth up to **2 points**: as much as most of the Match error. Flagging nothing costs the full 2.
- Kept costs nothing at or above 85 %, and **0.2 points per percentage point** below it. So the best strategy is to
  sit just above 85 %, not at 100 %.
- Stable counts half as much as Match.

### 4.4 What the leaderboard adds (`--hard`)

The leaderboard changes each photo before your filter sees it (`new_light` and `add_anomalies` in scoring.py):

- **New light**: per-channel gain ~N(1, 0.05) clipped to [0.88, 1.12], times an overall brightness U(0.88, 1.10), a
  gamma U(0.92, 1.08), a linear brightness gradient of up to ±5 % across the image, then JPEG re-compression at
  quality 88 to 95. All frames of one capture get the same light.
- **Planted anomalies**: each well has a 6 % chance of getting one of 5 artefacts: glare (bright white blob), shadow
  (dark blurred ellipse), smudge (brownish blob), text (yellow rectangles like the watermark) or a pipette tip (light
  grey disc with a dark centre).

`python evaluate.py <filter> --hard` does the same on the public photos. The leaderboard does it on photos you don't
have.

### 4.5 Baselines

| Filter | Plain photos | `--hard` (leaderboard-like) |
|---|---|---|
| Camera as is (no change) | 9.2 | ~14.4 |
| Original starter filter (plastic white balance) | 7.19 | ~7.6 to 8.6 |
| "Paint every well the same colour" cheat | ~45 | — |
| **This solution** | **2.99** | **~3.2 to 4.0** (3.73 at seed 777) |

---

## 5. The solution in one picture

```
photo (uint8 RGB) ──► [1] white balance on the plastic ──► balanced image
                                                               │
                              ┌────────────────────────────────┴───────────────────────────┐
                              ▼                                                            ▼
           [2] Lab transform: compress L, boost chroma                 [3] cut a 40×40 crop around each well
                              │                                                            │
                              ▼                                                  small CNN → P(spoiled)
                      corrected image                                                       │
                              │                                              wells with P > 0.5
                              └──────────────────► return (corrected image, flagged wells) ◄┘
```

The code is [submission/filter.py](./submission/filter.py) (about 100 lines) plus the network weights
`submission/anomaly.pt` (0.5 MB). [sdl_filter/](./sdl_filter) holds identical copies, and
[sdl_filter.zip](./sdl_filter.zip) is the file to upload.

---

## 6. Step 1: white balance on the plastic (`_balance`)

**Goal:** undo changes in the colour and brightness of the light.

**Where to measure white.** Between every 2×2 group of wells there is a small patch of bare plastic. With 4 rows and
6 columns there are 3 × 5 = **15 such "junctions"**. `_junctions` puts each one at the mean of its four surrounding
well centres.

**Measuring.** At each junction the code takes the per-channel **median** of a 7 × 7 pixel patch
(half-size `h = 3`). The median ignores a few odd pixels (a speck of dirt, a JPEG artefact).

**Dropping bad junctions.** A junction can be covered by the watermark text, a hand or a planted shadow. For each
junction the code computes the gain it would imply, in log space: `log(plastic_good / plastic_measured)`, per channel.
A junction is kept only if all three of its log gains are within **0.15** of the median over all junctions (about
±16 %). If fewer than **5** survive, all 15 are used.

**Applying.** The gain is `exp(median log gain of the good junctions)`, one number per channel. Every pixel is
multiplied by it in sRGB and clipped to 0 to 255.

**Why logs and medians?** Light acts multiplicatively, so log gains are additive and symmetric (×1.1 and ÷1.1 are equally
far from 1). Medians make the estimate robust to a minority of corrupted junctions.

**Why sRGB and not linear light?** Physically, gains should act on linear light. But the camera applies its own
processing that isn't a clean sRGB curve, and in testing the sRGB gain scored better (6.94 vs 7.27 on the plain
photos; see section 10).

**Why one gain for the whole image and not a gradient?** Fitting a brightness plane across the junctions was tried. It
helped one seed and hurt the others: 15 noisy points are too few to estimate a slope reliably.

---

## 7. Step 2: compress lightness, boost chroma (`_shrink`)

**Goal:** remove the drift that white balance misses, without losing the differences between recipes.

### 7.1 The transform

After white balance the image is converted to Lab (OpenCV, float, D65 white, the same family as the scorer's Lab).
Each pixel is moved relative to a pivot colour `(L, a, b) = (70, 0, 0)`, a light grey:

```
L' = 70 + SHRINK_L × (L − 70)        SHRINK_L = 0.2   → lightness differences shrink to 20 %
a' = SHRINK × a                      SHRINK   = 1.1   → chroma grows by 10 %, hue unchanged
b' = SHRINK × b
```

Then it converts back to sRGB and clips to 0 to 255.

### 7.2 Why it lowers the score

- **Most remaining error is in lightness.** Fresh paint settling makes wells lighter. Leftover light changes (gamma, the
  brightness gradient, the camera's auto-exposure) mostly move L. Compressing L by 5× shrinks those errors in Match and
  Stable a lot.
- **Recipes differ mostly in hue and chroma.** A green and an orange well differ mainly in `a` and `b`, so they stay far
  apart after the transform.
- **Kept would drop below 85 %** if only L were compressed: some recipe differences are in lightness. Boosting chroma by
  10 % makes the hue/chroma differences bigger and brings Kept back to about 87 %, just above the line. Above 85 %
  Kept earns nothing, so trading the surplus for lower Match and Stable is the right move under this formula.
- **Why a pivot of L = 70?** Most well colours sit around L 50 to 80, so pulling towards 70 keeps the compressed colours
  away from black and white, where clipping would destroy information.

### 7.3 Why this is allowed

The rules forbid lists of photos and painting wells with "a colour you looked up". This transform is the same fixed
mathematical function for every pixel of every photo. It never looks at which photo, recipe or target it is processing.

### 7.4 The cost (be aware for the live final)

Compressing L means **two recipes that differ mainly in how much white they contain read as more similar** (their
lightness difference is cut to 20 %). On the leaderboard that is rewarded. In the live robot final it could make the
optimiser less sensitive to the white fraction. A gentler setting (`SHRINK=1.0, SHRINK_L=0.4`) keeps more lightness
information and scored about 3.4 to 4.1.

---

## 8. Step 3: anomaly flags with a small CNN (`_crops`, `_flags`, `Net`)

**Goal:** name the spoiled wells, worth up to 2 points.

### 8.1 Framing as an ML problem

- **Unit:** one well in one photo → binary classification: spoiled (1) or clean (0).
- **Input:** a 40 × 40 RGB crop centred on the well, covering 1.6 well radii on each side (3.2 radii wide). It includes the
  well, its white rim and some plastic around it, so a shadow or hand that spills over is visible. Each crop is cut
  from the **white-balanced** image (after step 1, before step 2), so the network sees fairly consistent colours.
  `cv2.warpAffine` with `INTER_AREA` resizes the region to 40 × 40 whatever the well radius.
- **Output:** one logit; `sigmoid(logit) > 0.5` → flag the well.

### 8.2 Where the labels come from (training data)

There is only one real spoiled photo, far too little to learn from. But the leaderboard plants its anomalies with
`add_anomalies` from scoring.py, which is public. So the training set is built with the **same generator**, on the
public photos:

1. For each of the 435 photos and each of 8 random seeds (101 to 108): apply `new_light` (as the leaderboard does),
   then `add_anomalies` at a rate of **12 %** (twice the leaderboard's 6 %, to get more positive examples).
2. Every well hit by a planted anomaly, plus the real hand-covered wells, is labelled 1. All others are 0.
3. White-balance the photo (step 1) and cut the 24 crops.

Result: **83,520 training crops** (12.2 % positive). The validation set is the same process with **different seeds**
(201, 202) and the **real leaderboard rate of 6 %**: 20,880 crops (6.3 % positive).

The random generator for anomalies uses the key `[seed, photo_number, 7]`. The scorer uses `[seed, photo_number]`, so
the training anomalies are never the same ones that `evaluate.py --hard` plants, for any seed.

**Is this overfitting to the photos?** The leaderboard uses different frames (seconds to minutes apart) with new
light. The network learns what glare, shadow, smudge, text and a pipette tip **look like** over a well, which doesn't
depend on the specific frame. Clean real wells include the watermark text, lamp reflections and all the paint colours,
and the network learned not to flag them (no false positives on the plain public photos).

### 8.3 Network architecture (`Net`)

A small VGG-style CNN, about 120k parameters:

| Layer | Output size |
|---|---|
| Input (RGB / 255) | 3 × 40 × 40 |
| Conv 3×3 (24) → BatchNorm → ReLU | 24 × 40 × 40 |
| Conv 3×3 (24) → BatchNorm → ReLU | 24 × 40 × 40 |
| MaxPool 2×2 | 24 × 20 × 20 |
| Conv 3×3 (48) → BatchNorm → ReLU | 48 × 20 × 20 |
| Conv 3×3 (48) → BatchNorm → ReLU | 48 × 20 × 20 |
| MaxPool 2×2 | 48 × 10 × 10 |
| Conv 3×3 (64) → BatchNorm → ReLU | 64 × 10 × 10 |
| MaxPool 2×2 | 64 × 5 × 5 |
| Conv 3×3 (96) → BatchNorm → ReLU | 96 × 5 × 5 |
| Global average pool → Flatten | 96 |
| Linear | 1 (logit) |

All convolutions use padding 1. At inference the 24 crops of a photo go through as one batch of 24, which takes a few
milliseconds on a CPU.

### 8.4 Training

- Loss: binary cross-entropy with logits (`BCEWithLogitsLoss`), no class weighting.
- Optimiser: AdamW, weight decay 1e-4, with a **OneCycle** learning-rate schedule peaking at 3e-3.
- 8 epochs, batch size 256, `torch.manual_seed(0)`, 8 CPU threads, about 3 minutes per epoch on a laptop.
- Augmentation per batch: random horizontal flip (p = 0.5), random vertical flip (p = 0.5), and a random per-crop,
  per-channel brightness factor U(0.9, 1.1). This makes the network robust to leftover light differences and to
  where the artefact sits inside the crop.

Validation F1 per epoch (best threshold): 0.975, 0.982, 0.993, 0.997, then **1.000** from epoch 5 on. In the last
epoch F1 = 1.0 for every threshold from 0.35 to 0.9, so 0.5 is a safe middle value.

### 8.5 Result in the real scorer

F1 = **1.00** on the plain photos (the real hand: 16/16 wells, no false positives) and on every `--hard` seed tested
(about 600 to 660 planted anomalous wells per run). That removes the full 2-point penalty.

Weights are stored as a PyTorch `state_dict` (`anomaly.pt`), loaded with `weights_only=True`. PyTorch is on the
leaderboard's allowed list, so ONNX export wasn't needed.

---

## 9. Walkthrough of `filter.py`

| Piece | What it does |
|---|---|
| Constants at the top | The tunable hyperparameters (section 11). Each can be overridden with an environment variable for experiments, e.g. `SHRINK_L=0.4 python evaluate.py submission` |
| `torch.set_num_threads(2)` | Keeps CPU use modest on the shared leaderboard server |
| `Net` | The CNN from section 8.3 |
| `_net = ...load_state_dict(...)` | Loads the weights once, when the file is imported, not on every photo |
| `_junctions(wells)` | The 15 plastic points between 2×2 groups of wells |
| `_balance(image, info)` | Step 1: robust white balance, returns a uint8 image |
| `_crops(img, info)` | Cuts 24 crops of 40 × 40, in order A1, A2, ..., D6 |
| `_flags(balanced, info)` | Runs the CNN, returns the list of well names with P(spoiled) > `FLAG_TH` |
| `_shrink(img)` | Step 2: the Lab transform |
| `correct(image, info)` | Runs the three steps and returns `(corrected_image, flagged_wells)`. Each step sits in its own `try/except`, so one failing step falls back to its input instead of crashing the scorer |

Runtime is about 0.1 to 0.3 s per photo; the limit is 10 s.

---

## 10. What was tried, and the numbers

All runs use the same scoring code. "Plain" = the public photos; "hard1/hard2" = `--hard` with seeds 1 and 2. Rows 1 to
5 have no flags yet (so they include the 2-point Flags penalty).

| # | Change | Plain | hard1 | hard2 | Verdict |
|---|---|---|---|---|---|
| 0 | Original starter (one median plastic gain, no outlier rejection) | 7.19 | 7.59 | 8.58 | baseline |
| 1 | Robust junction balance in sRGB (outlier junctions dropped) | 6.94 | 7.90 | 8.77 | kept |
| 2 | Same gain applied in linear light | 7.27 | 7.89 | 8.82 | rejected |
| 3 | Spatial brightness plane fitted to the junctions | 7.61 | 7.86 | 8.54 | rejected (unstable) |
| 4 | White reference from a ring of rim/plastic around each well | 11.04 | 11.67 | 11.99 | rejected (the rim is tinted by the paint) |
| 5 | Uniform Lab shrink 0.85 towards L = 70 | 6.32 | 7.27 | — | kept idea |
| 6 | #1 + #5 + CNN flags | 4.32 | 5.27 | 6.02 | flags remove 2 points |
| 7 | Chroma 0.85, L 0.5 | 3.47 | 4.38 | 4.71 | better: separate L and chroma |
| 8 | Chroma 1.0, L 0.2 | 3.22 | 4.18 | 3.88 | Kept 83 %, slightly under the line |
| 9 | **Chroma 1.1, L 0.2 (final)** | **2.99** | **3.87** | **3.70** | Kept 87 % |
| 10 | Chroma 1.2, L 0.0 (L removed completely) | 2.92 | 3.91 | 3.53 | about equal, but throws away all lightness |
| 11 | Chroma 1.15, L 0.15 | 3.04 | 4.01 | 3.67 | safer Kept (88 %), same score |
| 12 | Chroma 1.0, L 0.4 | 3.39 | 4.14 | 3.97 | gentler, keeps more lightness |

The final choice (#9) is among the best settings and doesn't discard lightness completely like #10 does.

Leaderboard-like scores vary by about ±0.4 between seeds, because each seed draws a different light per capture.
Differences smaller than that between settings aren't meaningful.

---

## 11. All hyperparameters

### 11.1 Inference (in `filter.py`)

| Name | Value | Meaning |
|---|---|---|
| `SHRINK` | 1.1 | Scale applied to Lab `a` and `b` (chroma). Above 1 boosts saturation and raises Kept |
| `SHRINK_L` | 0.2 | Scale of lightness differences around the pivot. Lower = less lightness drift, lower Kept |
| `PIVOT_L` | 70 | The lightness that L is compressed towards |
| `FLAG_TH` | 0.5 | Probability above which a well is flagged |
| `CROP` | 40 | Side of the square crop fed to the CNN, in pixels |
| crop scale `k` | 1.6 | Crop half-width in well radii (a crop covers 3.2 radii) |
| junction patch half-size `h` | 3 | Each junction reads a 7 × 7 patch |
| junction outlier threshold | 0.15 | Max deviation in log gain (≈ ±16 %) from the median before a junction is ignored |
| minimum good junctions | 5 | Below this, all 15 are used |
| torch threads | 2 | CPU threads for the CNN |

### 11.2 Training the CNN

| Name | Value |
|---|---|
| Training seeds / anomaly rate | 101 to 108 / 12 % |
| Validation seeds / anomaly rate | 201, 202 / 6 % (the leaderboard rate) |
| Training / validation crops | 83,520 (12.2 % positive) / 20,880 (6.3 % positive) |
| Input scaling | RGB / 255 |
| Architecture | Conv widths 24-24-48-48-64-96, 3 max-pools, global average pool, linear |
| Loss | BCE with logits |
| Optimiser | AdamW, weight decay 1e-4 |
| Learning rate | OneCycle, max 3e-3 |
| Epochs / batch size | 8 / 256 |
| Augmentation | H-flip 0.5, V-flip 0.5, per-channel brightness × U(0.9, 1.1) |
| Random seed | `torch.manual_seed(0)` |

### 11.3 Fixed by the challenge (not tunable, for reference)

| Name | Value |
|---|---|
| Kept threshold | 0.85, penalty 20 per unit below |
| Flags weight | 2 × (1 − F1) |
| Production "same liquid" window | 10 min |
| Planted anomaly rate | 6 % per well |
| Time limit | 10 s per photo |

---

## 12. How to run it

```bash
cd SDL-Filter-Challenge
pip install -r requirements.txt torch          # torch is needed for the anomaly network
python evaluate.py sdl_filter.zip              # the public photos
python evaluate.py sdl_filter.zip --hard       # like the leaderboard: new light + planted anomalies
SHRINK=1.15 SHRINK_L=0.15 python evaluate.py submission --hard    # try other settings without editing the file
```

To upload, use `sdl_filter.zip` (it holds `filter.py` and `anomaly.pt`; both are needed).

The scripts that generated the training crops and trained the network were run from a scratch folder and aren't in
this repository. Sections 8.2 and 8.4 describe them fully if you need to retrain.

---

## 13. Limitations

- **Orange stays the weakest** (Match ≈ 3) because the camera's red channel is clipped at 255. That information is gone
  before the filter sees the photo.
- **The Kept margin is small** (87 % vs 85 %). If the leaderboard's photos have slightly smaller recipe differences, Kept
  could dip under 85 %. Each point below costs 0.2. `SHRINK=1.15, SHRINK_L=0.15` gives a little more margin.
- **Lightness compression** is tuned for the score, not for chemistry (section 7.4).
- **The anomaly network has only seen the leaderboard's 5 synthetic artefact types and one real hand.** A new kind of
  artefact in the live final (e.g. a pipette drop or a different glare shape) may not be recognised.
- The stability-blue recording still drifts by about 3.5 to 4 ΔE00 overnight even after correction: something in that
  recording (camera auto-exposure, real paint change) isn't captured by a single per-channel gain.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| Well | One of the 24 cups in the plate, named row letter + column number (A1 to D6) |
| Recipe | Amounts of red, yellow, blue, white paint, `[R, Y, B, W]` |
| Reference wells | The target recipe made several times before the run, used as the "true" target colour |
| Capture | A burst of 10 frames taken over a few seconds; frames 01, 05, 10 are public |
| Junction | The bare plastic point between four neighbouring wells |
| sRGB | The standard non-linear RGB encoding of camera images |
| White balance | Per-channel gains that make a known white surface look white again |
| Lab (CIELAB) | Colour space with lightness L and colour axes a (green–red) and b (blue–yellow) |
| Chroma | Colour saturation, `sqrt(a² + b²)` |
| ΔE00 | CIEDE2000 perceptual colour difference; ~1 is barely visible |
| F1 | Harmonic mean of precision and recall |
| CEID | The optimiser that chooses the next recipe |
