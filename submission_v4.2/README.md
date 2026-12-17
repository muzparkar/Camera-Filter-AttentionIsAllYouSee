# SDL filter v4.2

`filter.py` + `anomaly.pt` (zip both and upload). Run: `python evaluate.py submission_v4.2 --hard`.

1. **Light**: read the bare plastic at the 15 junctions between wells, drop spots that disagree, and fit a log-gain
   plane per sRGB channel (constant + x and y slope, robust refit) plus a bowl-shaped term (distance from the image
   centre squared, shared by the three channels: the lamp's light pattern), so the plastic matches `info["plastic"]`
   everywhere on the plate, including the difference between the centre and the edges. `RADIAL=0` turns the bowl off. Then refine the colour (not the brightness) on all the bright, near-neutral plastic between the wells:
   thousands of pixels instead of 15 spots, on a 4x smaller copy of the balanced photo, limited to +-5 %. The region is
   derived from each photo's well positions; if too little plastic is visible, the refinement is skipped.
2. **Colour**: measured on the challenge data, different recipes differ mostly in **hue** (60-72 % of their ΔE00),
   while light changes and settling show up mostly in **lightness** (70-92 % of the error) and **chroma magnitude**.
   So, in CIELAB:
   - lightness is compressed towards L=60 (`SHRINK_L=0.1`, `PIVOT_L=60`);
   - chroma is remapped `C -> 1.3 * 50 * (C/50)^0.7` (`CHROMA_S`, `CHROMA_P`): colours stay saturated, which keeps
     hue differences large in ΔE00, while differences in saturation are compressed;
   - colours outside the sRGB gamut are brought back by lowering chroma only (hue and lightness kept), using a
     precomputed table of the largest in-gamut chroma per (L, hue). Letting each RGB channel clip instead shifts hue.
3. **Flags**: a small CNN (`anomaly.pt`, ~0.5 MB, PyTorch CPU) classifies a 40×40 crop around each well as spoiled
   (glare, shadow, smudge, text, pipette tip, hand). It sees the image with the flat balance it was trained on.

**For the live test:** step 2 deliberately removes most lightness and saturation information, so the optimiser sees
mostly hue. Recipes that differ mainly in white content will look alike. To get the light correction alone, set
`SHRINK_L=1 CHROMA_S=1 CHROMA_P=1` (environment variables).

**For the live test** we also propose a small colour card next to the plate (grey ramp + four saturated
patches): it makes the two remaining error classes (tone-curve changes and light-spectrum shifts) measurable,
which no white reference can. Details and layout: [COLOUR_CARD.md](../COLOUR_CARD.md). The filter runs
unchanged without it.
