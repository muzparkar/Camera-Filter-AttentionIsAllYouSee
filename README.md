# SDL Filter: a light-robust camera filter for a self-driving paint lab

**Challenge 3.4, RAINBOT: Match a Target Color** (Fadwa El Mellouhi et al., AISCIA)

Team **Attention is all you see**. The final filter is in
[`submission_v4.2/`](submission_v4.2) (`filter.py` + `anomaly.pt`); [`sdl_filter_v4.2.zip`](sdl_filter_v4.2.zip) holds
the same two files, ready to upload.

| File | What it is for |
|---|---|
| [`report/`](report) | Two-page report for the judges: [`report.pdf`](report/report.pdf) and its LaTeX source |
| [`submission_v4.2/`](submission_v4.2) | **The final filter:** `filter.py` (the code) and `anomaly.pt` (the anomaly CNN's weights) |
| [`sdl_filter_v4.2.zip`](sdl_filter_v4.2.zip) | The same two files, zipped for upload |
| [`notebook.ipynb`](notebook.ipynb) | Walkthrough of the filter and its results, with saved outputs |
| [`evaluate.py`](evaluate.py) | Scores a filter like the leaderboard does (organisers' script) |
| [`rank_trials.py`](rank_trials.py) | Checks whether the exact target recipe reads closest to the reference in each run |
| [`compare.py`](compare.py) | Shows two liquids before and after the filter, with the colour difference between them |

The full list is in [Repository layout](#repository-layout).

## Overview

**The problem.** Challenge 3.4 (RAINBOT: Match a Target Color) asks for a filter that keeps the robot's colour readings
accurate when the light changes. In this self-driving lab, an Opentrons OT-2 robot mixes red, yellow, blue and white paint in a 24-well
plate, a phone camera photographs the plate, and an optimiser (CEID) picks the next recipe from the colour the camera
reads. The camera is the weak link: when the room light changes, the same liquid photographs as a different colour. In
all three of the lab's production runs (green, orange, blue), CEID made **exactly the target recipe**, yet the camera
read it 3.5 to 7 ΔE00 away from the reference wells, while wrong recipes scored better. The optimiser was being steered by the light, not the paint.

**What the filter does.** `correct(image, info)` takes one 1280 × 720 photo, the well centres and the colour of the
white plate plastic in good light, and returns a corrected photo plus the wells it does not trust. It runs three
stages, with no learned colour model and no knowledge of recipes:

1. **White balance from the plate's own plastic.** The bare plastic between the wells is a white reference in every
   photo. A smooth light model (a gain per channel, a tilt across the plate and a lamp "bowl") is fitted to it and
   divided out, then the colour is fine-tuned on thousands of plastic pixels.
2. **Lab remap.** Leftover light changes and settling paint mostly move lightness and saturation; different recipes
   differ mostly in hue. The filter compresses lightness, flattens saturation differences and keeps hue exactly.
3. **Anomaly flags.** A small CNN looks at each well and names those covered by a hand, glare, a shadow, a smudge,
   text or a pipette tip.

**Headline results** (organisers' scorer with their synthetic new light and planted anomalies, `--hard --seed 871443`;
"raw camera" = the photo unchanged):

| | Raw camera | Filter |
|---|---|---|
| Score (lower is better) | 12.72 | **3.07** |
| Match: exact target vs reference, ΔE00 | 3.96 | **1.37** |
| Stable: same liquid later, ΔE00 (95th pct) | 13.52 | **3.40** |
| Kept: recipe differences kept (≥ 85 % needed) | 98 % | 85 % |
| Flags: F1 of spoiled wells | 0.00 | **1.00** |
| Rank of the exact target recipe among all trials (green / orange / blue) | 5 / 1 / 1 | **1 / 1 / 1** |

The raw camera ranks the exact green recipe **5th**, behind four wrong recipes. Through the filter, the target recipe
reads closest to the reference in **all three runs**. The filter takes at most 0.6 s per photo on a CPU (limit 10 s).

## Contents

- [Background](#background): the data and how filters are scored
- [Method](#method): the three stages, with equations and code
- [Validation](#validation): the three scripts and the results
- [Limitations](#limitations)
- [Reproduce](#reproduce)
- [Repository layout](#repository-layout)
- [Attribution](#attribution)

## Background

### The data

[`data/`](data) holds 435 photos (1280 × 720 JPEG, DroidCam on a phone), described in
[`data/README.md`](data/README.md) and `data/index.json` (well centres, read radius, which liquid is in which well,
recipes, known anomalies).

| Set | Photos | What |
|---|---|---|
| `production_green` | 75 | Reference plate (target recipe in 10 wells), then 24 trials chosen by CEID |
| `production_orange` | 69 | 5 reference wells, 21 trials, a photo of the finished plate |
| `production_blue` | 75 | 4 reference wells, 16 trials; plate washed, 8 more trials in reused wells |
| `stability_green` | 72 | 24 wells of one paint, a photo every 20 min for 24 h |
| `stability_orange` | 72 | The same with orange (only the first 8 h count: the paint settles) |
| `stability_blue` | 72 | The same with blue; the camera was moved twice |

A recipe `[R, Y, B, W]` is in units of 10 parts: `[0, 5, 2, 3]` is 0 red, 5 yellow, 2 blue, 3 white. Production photos
are frames 01, 05 and 10 of a 10-frame burst ("capture").

What is wrong with the raw photos, measured in the data:

- **The light changes.** Between the green reference photo and the trials, the white plastic itself moved by 4.4 ΔE00.
- **Reference wells already differ** by about 1 to 2.5 ΔE00 (pipetting, position): the floor for Match.
- **Fresh paint settles** and gets lighter (about 1 ΔE00 after 4 min, 7 after an hour), so production photos count as
  "same liquid" for 10 minutes only.
- **Orange is at the camera's limit:** its red channel sits at 254 to 255.
- **Anomalies:** a hand covers 16 wells in blue trial 6, frame 01; the camera app burns "using droidcam.app" into every
  frame; every well reflects the lamp.

### How filters are scored

[`scoring.py`](scoring.py) (the organisers' code, also used by the leaderboard) reads each well as **the median RGB inside
its circle** in the returned image, and compares colours in CIEDE2000 (ΔE00; under 1 is hard to see, 2 to 3 is visible
side by side).

| Metric | What is computed |
|---|---|
| **Match** | Median ΔE00 between the exact-target-recipe trial and the median of the reference wells, averaged over the three runs |
| **Stable** | Per liquid, every later reading against its first capture (10 min window in production, the whole recording in the 24 h sets); 95th percentile per set, averaged over six sets |
| **Kept** | Over all pairs of different recipes in a photo that differ by > 5 ΔE00 raw: Σ ΔE00 after / Σ ΔE00 before |
| **Flags** | F1 of the wells named as spoiled. Spoiled wells never count in Match or Stable |

$$
\text{Score} = \text{Match} + \frac{\text{Stable}}{2} + 20 \max(0,\ 0.85 - \text{Kept}) + 2\,(1 - \text{Flags})
\qquad \text{(lower is better)}
$$

With `--hard`, each capture first gets a **new light** (per-channel gain N(1, 0.05) clipped to [0.88, 1.12], times an
overall brightness U(0.88, 1.10), a gamma U(0.92, 1.08), a linear gradient of up to ±5 % across the image, JPEG
re-compression) and each well a 6 % chance of a **planted anomaly** (glare, shadow, smudge, text or a pipette tip).

## Method

![The four stages on one production photo](assets/04_pipeline_stages.jpg)

*The stages on one production photo: (1) the photo as received, (2) the flat balance the CNN sees, (3) the full light
correction, (4) the final output after the Lab remap. The final image looks grey and washed out on purpose: only the
colour inside the wells matters to the reader, and lightness has been compressed towards L = 60.*

![The filter's two branches](assets/pipeline.png)

*The colour branch produces the corrected photo the optimiser reads; the anomaly branch names the wells not to trust.*

Every stage sits in its own `try/except` in `correct()`: if one fails, its input is passed on, so the scorer never
crashes.

### 1. White balance from the plate's plastic

**Idea.** The colour a camera records is roughly (colour of the light) × (colour of the surface). The plate plastic is
the same in every photo, and `info["plastic"] = [226, 222, 216]` says how it looks in good light. So wherever the
plastic is visible, `known / measured` is the light's effect, per channel. The filter measures it at many places,
fits a smooth model of how it varies across the plate, and divides it out of every pixel.

**15 junctions.** Between every 2 × 2 group of wells is a small patch of bare plastic: 3 × 5 = 15 "junctions", each
placed at the mean of its four well centres. Each is read as the per-channel median of a 7 × 7 patch, which ignores
specks and JPEG noise. Light acts multiplicatively, so everything is done in log gains:

$$
g_{jc} = \ln \frac{P_c}{v_{jc}}
$$

where $P$ is `info["plastic"]` and $v_{jc}$ is the reading of junction $j$ in channel $c$.

![The 15 junctions and the well circles](assets/01_wells_and_junctions.jpg)

*Blue circles: the pixels the scorer reads. Squares: the 15 junctions; green = used, red = dropped as an outlier
(here j3).*

![One junction, zoomed](assets/02_junction_zoom.jpg)

*One junction zoomed in: the 7 × 7 patch whose median is read.*

**A robust gain plane with a lamp bowl.** One gain for the whole photo cannot remove a gradient (light brighter on one
side) or the lamp's pattern (brighter in the centre than at the edges). The light model, per sRGB channel c, is

$$
\ln \mathrm{gain}_c(x, y) = a_c + b_c\,x + c_c\,y + d\,r^2,
\qquad x = \frac{X - W/2}{W},\quad y = \frac{Y - H/2}{W},\quad r^2 = x^2 + y^2
$$

- $a_c$ is the overall colour cast, $b_c$ and $c_c$ a tilt across the plate, and $d$ a bowl around the image centre.
  The bowl is **shared** by the three channels: it is the shape of the lamp's light, not a colour.
- Junctions whose log gains are more than 0.15 (about ±16 %) from the median in any channel are dropped first (text,
  a hand, a shadow). If fewer than 8 survive, all 15 are used.
- Each fit is least squares followed by up to two refits that drop junctions with a residual above
  $\max(0.02,\ 3 \times \text{median residual})$, as long as at least 8 remain.
- $d$ is fitted first (with the plane, then averaged over the three channels); the plane is then refitted on the log
  gains with $d\,r^2$ removed. The gain map is clipped to [0.4, 2.5] and multiplies the photo in sRGB.

```python
A = np.stack([np.ones(len(pts)), xn, yn], 1)                                  # 15 junctions x (1, x, y)
d = float(_robust_lstsq(np.column_stack([A, r2]), logg, good)[3].mean())      # shared bowl
return _robust_lstsq(A, logg - d * r2[:, None], good), d                      # plane per channel
```

**Tint refinement on the plastic between the wells.** Fifteen 7 × 7 patches are few, so the colour (not the brightness)
is then refined on all the plastic between the wells. On a 4× smaller copy of the light-corrected photo, a pixel is
used if it is

- inside the well grid (its bounding box plus 0.45 well spacings),
- more than 0.52 well spacings from every well centre (away from the paint and its rim),
- near-neutral and bright: Lab chroma < 15 and 75 < L < 98.

If more than 30 pixels qualify, the median of those pixels gives a colour-only correction, normalised to the green
channel so brightness is untouched, and limited to ±5 %:

$$
u_c = \operatorname{clip}\left( \frac{P_c / P_G}{m_c / m_G},\ 0.95,\ 1.05 \right)
$$

where $m$ is the median colour of the selected pixels.

![Plastic pixels used for the refinement](assets/03_between_wells_pixels.jpg)

*Magenta: the 4,012 pixels (of 320 × 180) used for the refinement on this photo; blue box: the well-grid region.*

### 2. Lab remap

**Idea.** After the light correction, what still varies between photos of the same liquid (leftover light changes,
gamma, paint settling) moves mostly **lightness** and the **size of the chroma**. What separates one recipe from another
is mostly **hue**: a green and an orange differ in which colour they are far more than in how light they are. So the
filter, in CIELAB ($L$ = lightness, $C$ = chroma, $h$ = hue angle), shrinks lightness differences, flattens chroma
differences, and never touches hue:

$$
\begin{aligned}
L' &= 60 + 0.1\,(L - 60) && \text{lightness differences shrink to 10 \%, around } L = 60 \\
C' &= 1.3 \cdot 50 \left( \frac{C}{50} \right)^{0.7} && \text{chroma power curve} \\
h' &= h && \text{hue kept exactly} \\
C' &\le 0.995\, C_{\max}(L', h) && \text{gamut mapping by chroma only}
\end{aligned}
$$

- **Lightness compression.** Lightness noise drops tenfold, which removes most of the settling and leftover exposure
  error.
- **Chroma power curve.** With an exponent below 1, differences between saturated colours shrink (the slope
  $dC'/dC = 0.91\,(C/50)^{-0.3}$ is 0.91 at $C = 50$ and 0.79 at $C = 80$), while every colour stays saturated
  ($C = 50$ becomes 65). A saturated colour keeps hue
  differences large in ΔE00, which is what keeps recipes apart (Kept ≥ 85 %).
- **Hue-preserving gamut mapping.** The remapped colour can fall outside what sRGB can show. Letting each RGB channel
  clip would shift the hue. Instead, a 101 × 360 table of the largest in-gamut chroma for every (L, hue) is built once
  by bisection, and only chroma is lowered to fit.

```python
Ln = PIVOT_L + SHRINK_L * (L - PIVOT_L)                       # 60, 0.1
Cn = CHROMA_S * 50.0 * np.power(np.maximum(C, 1e-6) / 50.0, CHROMA_P)   # 1.3, 0.7
Cn = np.minimum(Cn, _CMAX[li, hi] * 0.995)                    # largest in-gamut chroma at (L', hue)
out = np.stack([Ln, Cn * np.cos(h), Cn * np.sin(h)], -1)      # same hue h
```

The remap is one fixed function applied to every pixel of every photo. It never looks at which photo, recipe or target
it is processing. The constants can be overridden with environment variables for experiments (`SHRINK_L`, `PIVOT_L`,
`CHROMA_S`, `CHROMA_P`, `FLAG_TH`, `RADIAL=0` to drop the bowl); the defaults above are the final filter.

### 3. CNN anomaly flags

**Idea.** Name the wells that are spoiled in this photo, so they can be ignored. Each well is classified on its own
from a small crop around it.

**Crops.** A 40 × 40 RGB crop centred on each well, covering 1.6 well radii on each side, so a shadow or hand that
spills over the rim is visible (`cv2.warpAffine`, `INTER_AREA`, whatever the well radius). The 24 crops of a photo go
through the network as one batch; a well is flagged if `sigmoid(logit) > 0.5`.

**Architecture.** A small VGG-style CNN (about 120k parameters, `anomaly.pt` is 0.5 MB), all convolutions 3 × 3 with
padding 1:

| Layers | Output |
|---|---|
| Input (RGB / 255) | 3 × 40 × 40 |
| 2 × (Conv 24 → BatchNorm → ReLU), MaxPool 2 | 24 × 20 × 20 |
| 2 × (Conv 48 → BatchNorm → ReLU), MaxPool 2 | 48 × 10 × 10 |
| Conv 64 → BatchNorm → ReLU, MaxPool 2 | 64 × 5 × 5 |
| Conv 96 → BatchNorm → ReLU, global average pool | 96 |
| Linear | 1 logit |

**Synthetic training data.** The public data has a single real spoiled photo, far too little to learn from. But the
organisers' anomaly generator (`add_anomalies` in `scoring.py`) and light generator (`new_light`) are public, so the
training set was built with them:

- For each of the 435 photos and 8 seeds (101 to 108): apply `new_light`, then `add_anomalies` at a 12 % rate (twice the
  leaderboard's 6 %, for more positives). Planted wells and the real hand-covered wells are labelled 1, all others 0.
- Validation: the same with seeds 201 and 202 at the leaderboard's 6 % rate.
- The anomaly random generator was keyed `[seed, photo, 7]`; the scorer uses `[seed, photo]`, so the training anomalies
  are never the ones `evaluate.py --hard` plants.
- 83,520 training crops (12.2 % positive), 20,880 validation crops (6.3 % positive).
- Training: binary cross-entropy with logits, AdamW (weight decay 1e-4), OneCycle learning rate peaking at 3e-3,
  8 epochs, batch 256, `torch.manual_seed(0)`. Augmentation: horizontal and vertical flips (p = 0.5 each) and a
  per-channel brightness factor U(0.9, 1.1).
- Validation F1 reached 1.000 from epoch 5 on, for every threshold from 0.35 to 0.9 in the last epoch.

**Why it sees the simply-balanced image.** The network was trained on crops balanced with one gain per channel (the
median log gain of the good junctions). The final filter's light correction is more elaborate, but feeding the
network anything other than what it was trained on would shift its inputs. So `correct()` computes that flat balance
separately, only for the CNN, and the corrected output uses the full light model.

![The real hand, blue trial 6, frame 01](assets/05b_hand_photo.jpg)
![The CNN's crops and probabilities for that photo](assets/05_cnn_crops_hand.jpg)

*The one real anomaly in the data (a hand over blue trial 6, frame 01) and the 24 crops the CNN sees, with its
probability per well. Red = flagged.*

## Validation

### The three scripts

| Script | Question it answers |
|---|---|
| [`evaluate.py`](evaluate.py) | The organisers' scorer: Match, Stable, Kept, Flags and the Score. `--hard` adds the leaderboard's new light and planted anomalies; `--seed` fixes them |
| [`rank_trials.py`](rank_trials.py) | The failure from the problem statement, checked directly: in each production run, does the **exact target recipe** read closest to the reference, ahead of every wrong recipe, and by what gap? `none` instead of a filter gives the raw camera |
| [`compare.py`](compare.py) | What the filter does to a pair of liquids: their colours before and after, the ΔE00 between them, and a side-by-side picture (input and filtered photo, wells circled, colour swatches) |

`rank_trials.py` and `compare.py` replay exactly what the scorer does (same light and anomalies for a seed, same well
reading, spoiled wells left out). `rank_trials.py` scores each trial as the median ΔE00 of all its readings to the
reference (as Match does). `compare.py` reads each liquid from its first capture and gives the ΔE00 between the two
median colours, so its numbers are close to, but not the same as, the other two scripts.

### Results

All with `--hard --seed 871443`; the baseline is the raw camera (`examples/camera_as_is.py` for `evaluate.py`, `none`
for `rank_trials.py`).

**Scorer (`evaluate.py`).**

| | Raw camera | Filter |
|---|---|---|
| Match (green / orange / blue) | 3.96 (6.63 / 3.11 / 2.15) | **1.37** (1.37 / 0.72 / 2.03) |
| Stable | 13.52 | **3.40** |
| Stable per set: prod-blue / prod-green / prod-orange | 7.71 / 10.03 / 10.18 | 2.27 / 1.81 / 2.64 |
| Stable per set: stab-blue / stab-green / stab-orange | 24.74 / 13.16 / 15.27 | 7.47 / 1.24 / 4.95 |
| Kept | 98 % | 85 % |
| Flags F1 (682 spoiled wells) | 0.00 | **1.00** |
| **Score** | 12.72 | **3.07** |

On the photos as they are (no `--hard`) the raw camera scores 9.23 and the filter 2.16. The synthetic light differs per
seed, so scores vary: on seeds 1, 2 and 3 the filter scores 2.41, 2.39 and 2.61.

**Does the target recipe win? (`rank_trials.py`).** Distance of the exact target recipe to the reference, against the
closest wrong recipe:

| Run | Raw camera: target / closest wrong → rank | Filter: target / closest wrong → rank |
|---|---|---|
| Green | 6.63 / 4.88 (trial 14) → **5th** | **1.37** / 1.52 (trial 22) → **1st** |
| Orange | 3.11 / 4.63 → 1st | **0.72** / 4.38 → **1st** |
| Blue | 2.15 / 11.37 → 1st | **2.03** / 5.82 → **1st** |

Through the raw camera, four wrong green recipes read closer to the target than the target itself, which is the
failure that steered CEID wrong. Through the filter, the target is first in all three runs. In green the margin is
small (0.15 ΔE00), and the runner-up, trial 22 `[0, 3, 2, 5]`, differs from the target `[0, 5, 2, 3]` only by yellow
swapped for white; see [Limitations](#limitations).

**What it looks like (`compare.py`).** The green reference against the exact target recipe (trial 12), made later in
different light:

![Green reference vs the exact target recipe, before and after the filter](assets/06_compare_green_target.jpg)

*Top: the reference plate, as received and filtered; middle: trial 12; bottom: the median colours. ΔE00 between
reference and target drops from 5.15 to 1.22.*

## Limitations

- **Recipes that differ mainly in white read close together.** Adding white mostly changes lightness, which the remap
  compresses tenfold. Green trial 22 `[0, 3, 2, 5]` reads 16.13 ΔE00 from the reference `[0, 5, 2, 3]` before the
  filter (light change included) and 0.81 after. For an optimiser this means a weaker signal along the white
  direction. `SHRINK_L` controls the trade-off.

  ![Green reference vs trial 22 (more white)](assets/07_compare_green_more_white.jpg)

- **Hue can drift when the plastic is overexposed or the room light changes.** The light model assumes the plastic
  reading is valid. When the plastic is clipped at 255 (bright light, the synthetic brightness increase), the gains are
  estimated from saturated values. When daylight turns into lamp light, the spectrum changes in a way white plastic
  cannot reveal. Both show up as hue shifts, which the remap keeps. They are the main remaining error in the 24-hour
  sets (stab-blue 7.47 and stab-orange 4.95 above).
- **The CNN was trained on synthetic anomalies.** It has seen the organisers' five planted artefact types and one real
  hand. A new kind of artefact (a drop on the lens, a different glare shape) may not be recognised. The training
  scripts are not in this repository; the recipe above is complete enough to rebuild them.
- **Tuned on three production runs.** The remap constants and thresholds were chosen on the public photos of three
  colours (green, orange, blue). New colours, new plates or a different camera position were not available to test.
- Orange's red channel is clipped by the camera before the filter sees the photo; that information cannot be
  recovered.

## Reproduce

The leaderboard runs Python 3.12; the commands below were checked with these pinned versions (on Python 3.14). From the
repository root:

```bash
pip install -r requirements-leaderboard.txt      # numpy, scipy, opencv, pillow, scikit-image, onnxruntime, torch (CPU)
```

Score the filter like the leaderboard, and the raw camera as the baseline (a few minutes each):

```bash
python evaluate.py submission_v4.2 --hard --seed 871443
python evaluate.py examples/camera_as_is.py --hard --seed 871443
python evaluate.py submission_v4.2                       # the photos as they are
```

Rank the trials of each production run, raw camera and filter:

```bash
python rank_trials.py none --hard --seed 871443
python rank_trials.py submission_v4.2 --hard --seed 871443
```

Draw the two comparisons (written to `compare_out/`; the copies in `assets/` were converted to JPEG):

```bash
python compare.py submission_v4.2 production_green reference trial-12 --hard --seed 871443
python compare.py submission_v4.2 production_green reference trial-22 --hard --seed 871443
```

Try other remap settings without editing the file, e.g. more lightness information:

```bash
SHRINK_L=0.2 python rank_trials.py submission_v4.2 --hard --seed 871443
```

To upload, use `sdl_filter_v4.2.zip` (both `filter.py` and `anomaly.pt` are needed). The zip also works directly:
`python evaluate.py sdl_filter_v4.2.zip --hard`.

## Repository layout

| Path | What |
|---|---|
| `README.md` | This document |
| `report/` | Two-page report: `report.pdf` and its source `report.tex` |
| `assets/` | Figures used in this README and the report |
| `submission_v4.2/filter.py` | The filter: light model, Lab remap, CNN flags |
| `submission_v4.2/anomaly.pt` | CNN weights (PyTorch `state_dict`) |
| `sdl_filter_v4.2.zip` | The same two files, as uploaded |
| `evaluate.py` | Organisers' local scorer (Match, Stable, Kept, Flags, Score) |
| `scoring.py` | Organisers' scoring code, light and anomaly generators |
| `rank_trials.py` | Ranks each run's trials by distance to the reference |
| `compare.py` | Before/after colours, ΔE00 and a side-by-side picture for two liquids |
| `data/` | The 435 public photos, `index.json` and the organisers' data notes |
| `examples/` | Organisers' examples: raw camera, a flat-paint cheat, an ONNX filter |
| `starter_filter.py` | Organisers' starter filter |
| `notebook.ipynb` | Walkthrough with outputs: the filter's stages, flags, score, trial ranking, green example |
| `tools/build_dataset.py` | Organisers' script that built `data/` from the lab's archives |
| `requirements.txt`, `requirements-leaderboard.txt` | Minimal and exact (leaderboard) dependencies |
| `submission/`, `submission_v2/` … `submission_v4.1/`, `sdl_filter/`, `sdl_filter*.zip` (other than v4.2) | Earlier development snapshots, not documented here |

## Attribution

- **Challenge, data and scoring:** the SDL Filter Challenge organisers
  ([souhilsid/SDL-Filter-Challenge](https://github.com/souhilsid/SDL-Filter-Challenge)): the photos and their
  annotations (`data/`), `scoring.py`, `evaluate.py`, `examples/`, `starter_filter.py` and
  `tools/build_dataset.py`. Their synthetic light (`new_light`) and anomaly (`add_anomalies`) generators were used to
  build the CNN's training data.
- **Libraries:** NumPy, OpenCV (`opencv-python-headless`) and PyTorch in the filter; Pillow in the scripts; SciPy,
  scikit-image and onnxruntime are part of the leaderboard environment.
