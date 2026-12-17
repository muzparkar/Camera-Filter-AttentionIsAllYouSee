# Proposal for the live test: a small colour card next to the plate

*Team: Attention is all you see. The rules welcome non-software ideas in the final live test ("a light box, a colour
card, camera settings"). This is our colour-card proposal: why, what it looks like, and how our filter would use it.*

## Why (measured on the challenge data)

Our filter (v4.2) corrects everything the white plastic can reveal: overall colour cast, gradients across the plate,
and the lamp's centre-to-edge pattern. Two error sources remain that **no white reference can reveal, even in principle**:

1. **Tone-curve / gamma changes.** The phone applies a varying tone curve. A single white level cannot separate a gamma
   change from a brightness change: we measured that the residual signal in the plastic is 7-10x weaker than ordinary
   lighting variation, so even a trained estimator cannot recover it.
2. **Spectrum changes** (daylight vs lamp). Two light spectra can leave white plastic looking identical while shifting
   the paint colours. White carries zero information about the difference. This is the largest remaining instability in
   the 24-hour recordings (the orange set drifts ~4 dE00 as day changes to night).

Both become solvable with a few patches of **known, non-white colour** in the camera's view.

## The card

A matte-printed card, roughly 40 x 25 mm, fixed flat next to the plate (same distance from the camera as the plate,
not overhanging any well), for example taped to the deck on the plate's long side:

```
+------------------------------------------+
| K  W  g1 g2 g3 g4   R  Y  G  B           |
| K                                      K  |   K = black corner squares (finding the card)
+------------------------------------------+
```

- **Grey ramp W, g1..g4** (white, ~75 %, ~55 %, ~35 %, ~20 % reflectance): five known grey levels -> the tone curve /
  gamma can be fitted per photo instead of being invisible.
- **Saturated patches R, Y, G, B** (a strong red, yellow, green, blue): their measured shift from their known values
  reveals spectrum changes, which white cannot.
- **Three black corner squares**: simple, rotation-proof detection; no barcode needed.
- Matte paper or vinyl (no gloss), so the lamp does not reflect in it.
- Once printed, the card's patches are measured once in good light (the same way `info["plastic"]` was) and those
  values become the reference.

## How the filter uses it

1. Detect the card by its three corner squares; read the median colour of each patch (identical to how we read the
   plastic junctions today).
2. Fit the tone curve on the grey ramp (5 points per channel instead of 1), undo it.
3. Fit the colour correction on all patches including the saturated ones (a diagonal gain is no longer the only
   identifiable model: a 3x3 matrix becomes well-posed with 9+ known colours).
4. Everything else stays exactly as in v4.2. **If no card is detected, the filter runs unchanged** - the card only adds
   information, it is never required.

## What it would improve

- The tone-curve class of errors (~0.2 points on the leaderboard's simulated light; real on phones).
- The day/night spectrum drift (~0.3 points; the dominant error in the 24-hour orange recording).
- New colours in the final: a 3x3 correction fitted on known patches generalises to paints never seen before, with no
  risk of "looking up" well colours - the card is not a well.

We are happy to print and measure the card ourselves if the organisers are open to placing it on the deck for the live
test.
