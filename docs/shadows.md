# Keeping shadows

A shadow is the floor or wall getting darker near the subject. All three methods measure how much darker each background pixel is than it would be without the shadow, and darken the new colour by the same amount. The code is in [shadows.py](../src/bgswap/shadows.py).

![shadows on a wall and floor with each method](images/shadows_wall.jpg)

Method A skips this photo (dark, split backdrop). B and C both keep the shadow on the wall and floor. C's outline is sharper, but it also keeps the dark rail where the wall meets the floor.

## Method A, ratio (`--shadows ratio`)

1. Fit a smooth surface (a degree-3 polynomial) to the background pixels to estimate the backdrop without the shadow. The fit runs three times, and each pass leaves out pixels much darker than the current fit, so the shadow does not pull it down.
2. `shadow = 1 − pixel brightness / fitted backdrop brightness`, outside the subject only.
3. Fill a thin ring around the subject's edge from just outside it. Edge pixels mix subject and backdrop, and without this they read as a dark halo.
4. Keep only shadow patches that touch or come near the subject, so shadows cast by other objects are dropped.
5. Fade weak values out between 8% and 2% darkening instead of cutting them, so soft shadow edges stay smooth.

If the backdrop is not plain (a street, a room), the polynomial cannot describe it. Method A then keeps no shadow and prints a warning. It also gives up when less than 10% of the image is background.

## Method B, model (`--shadows model`)

The same darkness map, multiplied by a shadow probability from [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined) prompted with "a shadow". The probability is ramped linearly from 0 at `PROB_LOW` (0.1) to 1 at `PROB_HIGH` (0.4). CLIPSeg decides where the shadow is, and the ratio sets how dark it is. This stops dark objects from being kept as shadow, such as the spilled powder next to the jar. Because B exists for harder scenes, a busy backdrop only gives a warning and B carries on.

CLIPSeg's raw map shows its 16 px patch grid, so it is blurred before use to avoid blocky shadow edges.

## Method C, FDRNet (`--shadows fdrnet`)

The same as B, with [FDRNet](https://github.com/rayleizhu/FDRNet) (Zhu et al., ICCV 2021) in place of CLIPSeg. FDRNet is trained only to detect shadows, on SBU, a dataset of everyday photos with hand-labelled shadow masks. CLIPSeg is a general model that is asked about shadows in words.

- It runs at 640 px on the long side instead of CLIPSeg's 352 × 352, so its map needs no blur and shadow outlines stay sharp.
- It is MIT licensed, and its 44 MB checkpoint downloads from the repo's GitHub release on first use. The network is copied into [fdrnet.py](../src/bgswap/fdrnet.py) with its licence. It only needs `efficientnet-pytorch` (Apache-2.0).
- Its probabilities go through the same `PROB_LOW` to `PROB_HIGH` ramp as CLIPSeg's.

Other detectors were checked in December 2026 and left out: SILT, SDDNet, MTMT and FSDNet have no licence. SSIS, which pairs each object with its own shadow, is non-commercial. Its Apache-2.0 predecessor LISA needs Detectron2 and Google Drive weights. The SAM-based detectors (Detect-AnyShadow, AdapterShadow) host their weights only on Baidu.

All methods skip very dark backdrops (mean brightness below 0.1), where "how much darker" is noise. On a pure black backdrop the ratio is 0 / 0.

## Tuned constants

All of these are in [shadows.py](../src/bgswap/shadows.py) and were set on the sample photos:

| constant | value | meaning |
|---|---|---|
| `ALPHA_BG` | 0.05 | alpha below this counts as background |
| `NOISE_FLOOR` | 0.05 | shadow regions must be darker than 5% somewhere to count |
| `FADE_LOW`, `FADE_HIGH`, `FADE_WIDTH` | 0.02, 0.08, 0.02 | darkening fades out linearly from 8% to 2% within 2% of the diagonal around a kept region |
| `MAX_RESIDUAL` | 0.04 | busy-background limit for method A. Most plain backdrops scored 0.001 to 0.030 and the busy street 0.046, but the wrinkled cloth behind the flyaway hair scored 0.048, so the limit sacrifices that photo |
| `POLY_DEGREE` | 3 | degree of the backdrop fit |
| `MIN_BG_FRACTION` | 0.10 | skip shadows if less than 10% of the image is background |
| `MIN_BG_LUM` | 0.1 | skip shadows if the backdrop's mean brightness is below this. Shadow photos in `samples/` start at 0.20, the black-backdrop photo is 0.004 |
| `NEAR_FACTOR` | 0.5 | keep shadow patches within half the subject's diagonal |
| `EDGE_BAND` | 0.004 | ring around the subject to fill, as a fraction of the image diagonal |
| `PROB_LOW`, `PROB_HIGH` | 0.1, 0.4 | shadow probability ramp for methods B and C (set on CLIPSeg, used unchanged for FDRNet) |
| `FDRNET_SIZE` | 640 | long side FDRNet runs at. It was trained at 400 px; 640 gave sharper outlines on the samples |

## Results on the samples

On the 11 photos with a shadow or a tricky background:

- A worked on plain, light backdrops: cleanly on the bag, with flaws on the plant box and the full-body studio shot. It correctly refused the busy street and the dark scenes.
- B also handled the wall-and-floor dress photo and the flyaway hair photo, which A skipped, and fixed the jar.
- C gave the sharpest outlines, but by eye it rated good on 1 photo, flawed on 9 and failed on 1, against B's 6 / 4 / 1. It also marks dark things that are not shadows (powder grains, the wall-floor rail), and it misses soft, low-contrast shadows (the cloth behind the flyaway hair, the bag). B stays the recommended choice. C suits hard shadows on plain floors, where its sharper edges show.

The per-image table is in sections 3 and 4 of [the results notebook](../notebooks/results.ipynb).

## Known failures

- **A treats a dark object on the floor as shadow.** The jar's spilled powder and the marble veins become a dark smudge. Method B fixes this case.
- **B and C fail on spotlit scenes.** In `dark_spotlight_dress`, everything outside the spotlight counts as shadow.
- **C keeps some dark things that are not shadows.** A few of the jar's powder grains, and the dark rail where the wall meets the floor in `shadow_wall_dress`.
- **C misses soft shadows.** The soft shadow on the cloth behind the flyaway hair is mostly lost, and the bag's soft shadow breaks into streaks.
- **Coloured shadows lose their colour.** Light through tinted glass casts colour, but every method only keeps the darkening, so the shadow comes out grey.
- **Very faint shadows are mostly lost.** The small chair's soft shadow is close to the noise level, so little of it is kept.
- **The plain-background score does not fully separate plain from busy.** The flyaway-hair photo is a plain but wrinkled studio cloth, and it scores 0.048, above the 0.04 limit and above the busy street (0.046). So method A skips a backdrop it could have handled. Method B handles it.
- **The plant box keeps part of another shadow.** Besides the pot's own shadow, all three methods keep a patch of the window frame's shade in the lower right. One end of the patch lies within the "near the subject" distance, and the rule keeps whole connected patches. Its edge used to be speckled; the soft fade fixed that, but the patch itself stays.
- **The full-body studio shot** gets slight extra darkening from the studio vignette with method A.
