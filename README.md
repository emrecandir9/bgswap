# bgswap

Give it a photo of a person or a product and a hex colour. It returns the same photo on a flat background of that colour, and can keep the subject's shadow.

A live demo runs at [huggingface.co/spaces/emrecandir9/bgswap](https://huggingface.co/spaces/emrecandir9/bgswap), with nothing to install. It uses Hugging Face's free shared GPU (ZeroGPU), so each visitor gets a few minutes of GPU time per day, at about a second per photo.

![shadow methods on the jar photo](docs/images/shadows_jar.jpg)

## Run it

You need [uv](https://docs.astral.sh/uv/). Then:

```bash
uv run bgswap samples/shadow_bag_yellow.jpg -c "#1e90ff" --shadows ratio
```

This writes `samples/shadow_bag_yellow_bg.png`. The first run installs the dependencies (PyTorch and about 130 packages; on Linux with CUDA that is several GB) and downloads the model weights, about 450 MB for BiRefNet. All five models plus the shadow model come to about 3 GB.

Tests:

```bash
uv run pytest
```

The fast tests use a fake model and run in seconds. `uv run pytest -m slow` runs only the real-model tests, each model once (this downloads the weights).

Tested on macOS with an Apple M5 (PyTorch MPS) and Python 3.12. It picks CUDA, then MPS, then CPU, so it should run on Linux and Windows too. I have not tried those.

## Usage

```bash
uv run bgswap photo.jpg -c "#fff"                       # white background, BiRefNet
uv run bgswap photo.jpg -c "#1e90ff" --shadows model    # keep the shadow, method B
uv run bgswap a.jpg b.jpg c.jpg -c "f5f5dc" -o out/     # several files into a folder
uv run bgswap photo.jpg -c "#fff" --compare             # every model side by side, one grid
```

| flag | what it does |
|---|---|
| `-c, --color` | background colour, `#1e90ff`, `1e90ff` or `fff` (required) |
| `-m, --model` | `birefnet` (default), `birefnet-matting`, `ben2`, `inspyrenet`, `isnet` |
| `--shadows` | `none` (default), `ratio` (method A) or `model` (method B) |
| `--shadow-strength` | 0 to 1, how much of the shadow to keep (default 1) |
| `--compare` | run every model and write `<name>_compare.png` |
| `--models` | which models `--compare` runs, e.g. `birefnet,ben2` |
| `--device` | `auto` (default), `cuda`, `mps` or `cpu`. ISNet always runs on the CPU (ONNX Runtime) |
| `-o, --output` | output file (one input) or folder. A path without an extension is a folder. The format follows the extension (`.png`, `.jpg`, ...) |

A file that can't be opened is reported and skipped, and the other files still run. A bad colour, model, device, strength or output extension stops before anything loads.

A small web page does the same with a colour picker and examples. It's the page behind the [online demo](https://huggingface.co/spaces/emrecandir9/bgswap) (how the Space is built: [space/README.md](space/README.md)). To run it locally:

```bash
uv run --group demo python scripts/demo.py     # then open http://127.0.0.1:7860
```

From Python:

```python
from bgswap import change_background
res = change_background("photo.jpg", "#1e90ff", shadows="ratio")
res.image.save("out.png")       # also res.alpha, res.shadow, res.info (model, device, seconds, warnings)
```

## How it works

1. **Mask.** A segmentation model gives an alpha mask, from 0 (background) to 1 (subject), with soft values on hair and glass.
2. **Clean edge colours.** Edge pixels are a mix of subject and old background, so a blonde strand on a grey wall stays a little grey. Blur-fusion foreground estimation (Forte & Pitié, 2021) removes the old colour before compositing.
3. **Shadow (optional).** See below.
4. **Composite.** `background = colour × (1 − strength × shadow)`, then `out = alpha × foreground + (1 − alpha) × background`.

### Keeping shadows

A shadow is the floor or wall getting darker near the subject. So both methods measure how much darker each background pixel is than it would be without the shadow, and darken the new colour by the same amount.

**Method A, ratio (`--shadows ratio`).** It fits a smooth surface (a degree-3 polynomial) to the background pixels to estimate the backdrop without the shadow. The fit skips pixels much darker than itself, so the shadow does not pull it down. Then `shadow = 1 − pixel / fitted backdrop`. Weak values fade out smoothly, and dark patches that are not near the subject are dropped. If the backdrop is not plain (a street, a room), the fit cannot describe it, so the method keeps no shadow and prints a warning. Both methods also skip very dark backdrops, where "how much darker" is just noise.

**Method B, model (`--shadows model`).** The same darkness map, multiplied by a shadow probability from [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined) prompted with "a shadow". This stops dark objects from being kept as shadow (the spilled powder in the jar photo above). It also works on darker or split backgrounds where method A gives up.

![shadows on a wall and floor](docs/images/shadows_wall.jpg)

## Results

The full results are in [notebooks/results.ipynb](notebooks/results.ipynb). It is saved with its outputs, so you can read it without running anything. It runs every model and both shadow methods on the 15 stock photos in [samples/](samples/CREDITS.md), each chosen for a hard case: hair, glass, sheer fabric, white on white, a dark scene, a busy street, and hard and soft shadows.

I rated every output by eye as good, flawed or failed. Fifteen photos show how each model copes with hard cases but are too few to measure accuracy, so the [measured benchmark](#measured-benchmark) below scores the same models against ground-truth masks.

| model | good / flawed / failed (15 images) | median seconds per image (M5, latest run) |
|---|---|---|
| birefnet (default) | 11 / 4 / 0 | 1.31 |
| inspyrenet | 11 / 4 / 0 | 1.10 |
| birefnet-matting | 10 / 4 / 1 | 1.39 |
| ben2 | 10 / 5 / 0 | 1.30 |
| isnet | 7 / 5 / 3 | 0.91 |

Times vary between runs on this laptop: an earlier run, before a long benchmark had heated the machine, gave 0.84 s for InSPyReNet and 0.72 s for ISNet. BiRefNet stayed at 1.3 s. The order is the same in every run.

![models on glass](docs/images/compare_glass.jpg)

- **BiRefNet stays the default.** It had no failures, has the cleanest fine edges (hair, net fabric), and is what the brief suggested.
- **InSPyReNet** tied on my count and is 15–35% faster across my runs, but its edges are softer.
- **BiRefNet-matting** is the only model that makes glass see-through (above). The same behaviour made small coloured bottles almost vanish in another photo.
- **BEN2** was the only one to keep the chair under a seated model. That can be right or wrong depending on what the shop wants.
- **ISNet** is the weak baseline. Hair comes out grey and see-through.

Shadows, on 11 photos with a shadow or a tricky background:

- **A** worked on plain, light backdrops: cleanly on the bag, with flaws on the plant box and the full-body studio shot (see below). It correctly refused the busy street and the dark scenes.
- **B** also handled the wall-and-floor dress photo and the flyaway hair photo, which A skipped, and fixed the jar.

### Measured benchmark

`uv run python scripts/benchmark.py` scores every model against ground-truth masks on 75 images: 25 random ones from each of three public test sets. The sets are DIS5K TE1 (simple objects), DIS5K TE4 (the most complex shapes) and P3M-500-NP (portraits with soft hair mattes). The script downloads about 1.4 GB of test data into the Hugging Face cache, not into the repo. Full tables, per-image numbers and the worst case of each set are in [docs/benchmark.md](docs/benchmark.md).

| model | MAE ↓ | IoU ↑ | edge MAE ↓ |
|---|---|---|---|
| birefnet | **0.009** | **0.947** | **0.047** |
| inspyrenet | 0.015 | 0.936 | 0.061 |
| ben2 | 0.016 | 0.922 | 0.073 |
| isnet | 0.017 | 0.930 | 0.075 |
| birefnet-matting | 0.059 | 0.706 | 0.150 |

MAE is the mean alpha error over the whole image, IoU is the mask overlap, and edge MAE is the error only near the true outline and on soft pixels, where the models actually differ.

- **BiRefNet comes first here too.** It is best on every set by MAE and edge error. InSPyReNet comes second, as in my by-eye count, and has the best overlap on the complex objects.
- **BiRefNet-matting is not a general model.** It ties BiRefNet on portraits but collapses on objects (IoU 0.53 on simple objects). It makes solid things partly see-through, the same behaviour that helped on glass, and it sometimes picks the wrong object (below: it keeps the whole box instead of the watch).
- **Some models were trained on these datasets.** BiRefNet was trained on DIS5K's training split and validated on its test splits, so its object scores are optimistic. BEN2 and ISNet were also trained on DIS5K. BiRefNet-matting was trained on P3M-10K. BiRefNet still wins on portraits, where it had no in-domain advantage over matting.

![worst simple-object case for BiRefNet](docs/images/benchmark_worst_dis-te1.jpg)

## Known failures

- **A treats a dark object on the floor as shadow.** The jar's spilled powder and the marble veins become a dark smudge. Method B fixes this case.
- **B fails on spotlit scenes.** In `dark_spotlight_dress`, everything outside the spotlight counts as shadow.
- **Coloured shadows lose their colour.** Light through tinted glass casts colour, but both methods only keep the darkening, so the shadow comes out grey.
- **Very faint shadows are mostly lost.** The small chair's soft shadow is close to the noise level, so little of it is kept.
- **"What is the subject?" depends on the model.** Spilled powder and a chair under a person are kept by some models and dropped by others. No flag lets the user choose yet.
- **The plain-background score does not fully separate plain from busy.** The flyaway-hair photo is a plain but wrinkled studio cloth, and it scores 0.048, above the 0.04 limit and above the busy street (0.046). So method A skips a backdrop it could have handled. Method B handles it.
- **The plant box keeps part of another shadow.** Besides the pot's own shadow, both methods keep a patch of the window frame's shade in the lower right. Its edge used to be speckled; the soft fade (below) fixed that, but the patch itself stays. One end of the patch lies within the "near the subject" distance, and the rule keeps whole connected patches. All five models also cut a notch where the pot's white rim meets the sunlit white wall.
- **The full-body studio shot** gets slight extra darkening from the studio vignette with method A.

## Decisions

The full reasoning is in [docs/design.md](docs/design.md). The short version:

- **CLI plus a results notebook.** The CLI runs in one command, and the notebook shows the comparison. An API server would add setup without showing anything more.
- **Several models, behind one registry.** The brief asks to compare models, and every model is wrong on a different image. Each model in [models.py](src/bgswap/models.py) is a loader that returns `predict(image) -> alpha`, so adding one is a single function. They load lazily, so you only download what you use. **RMBG-2.0 is left out**: it is gated and non-commercial. BiRefNet, BEN2, InSPyReNet (`transparent-background`) and ISNet (`rembg`) are MIT licensed. CLIPSeg is Apache-2.0.
- **Two shadow methods, both kept.** A has no model and is exact on plain backdrops. B costs a second model (about 0.6 GB) but handles the cases A gets wrong. Neither wins everywhere, so the user picks.
- **Skip rather than guess.** When the background is too busy or too small, method A returns no shadow plus a warning, so you get a clean cut-out instead of a smear.
- **Free stock photos only**, with credits, so the repo can be public.
- **BiRefNet's model code is pinned.** It loads with `trust_remote_code`, which runs Python code from its Hugging Face repo, so [models.py](src/bgswap/models.py) pins the exact revision I tested. A change upstream can't break or alter the default model.

Things that changed from the design during the build, each with a commit:

- **CLIPSeg instead of a dedicated shadow detector.** SILT and SDDNet were the plan, but neither repo has a licence, and their weights are only on Google Drive or Baidu. CLIPSeg is licensed and downloads by itself.
- **Degree-3 background fit, not degree 2.** Degree 2 could not follow a studio vignette, so a plain studio photo scored as busy (0.064, above the busy street's 0.046). Degree 4 started to absorb real soft shadows.
- **The busy-background score uses the median spread (MAD), not the standard deviation.** The standard deviation barely separated a noisy backdrop from a plain one.
- **Edge-band fill.** Mixed pixels at the subject's edge read as shadow and drew a dark halo. Shadow values in a thin ring around the subject are now filled in from outside the ring.
- **`--models`** was added so `--compare` can run a subset.
- **Soft shadow edges.** Darkening below 5% used to be cut to zero, which turned soft shadow edges into a speckled step (the plant box). It now fades out linearly between 8% and 2%. Which shadows are kept didn't change.
- **A measured benchmark** was added after the final review, to back the by-eye results with numbers.
- **After the Gemini review:** skip shadows on very dark backdrops (a pure black one painted the whole new background black), check the CLI flags before any model loads, treat an `-o` path without an extension as a folder, give PIL images the same EXIF and transparency handling as files, and skip shadow work when no subject is found.

### Tuned constants

All of these are in [shadows.py](src/bgswap/shadows.py) and were set on the sample photos:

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
| `PROB_LOW`, `PROB_HIGH` | 0.1, 0.4 | CLIPSeg probability ramp for method B |

## Code layout

```
src/bgswap/
  core.py      load image, colour parsing, foreground estimation, composite, change_background()
  models.py    the five segmentation models, one loader each
  shadows.py   shadow methods A and B
  compare.py   the side-by-side grid
  metrics.py   MAE, IoU and edge MAE against a ground-truth mask
  cli.py       command line
scripts/       benchmark.py (measured benchmark), demo.py (web page)
tests/         fast tests with a fake model, plus slow tests with the real ones
notebooks/     results.ipynb
samples/       15 stock photos and their credits
docs/          design.md, plan.md, ai-usage.md, benchmark.md
```

## Next steps

- **A bigger benchmark, and one for shadows.** 75 images is enough to rank the models but not to separate close ones. Shadows have no ground truth yet: pasting cut-outs onto backdrops with known shadows would give one.
- **Let the user choose the subject.** A text- or click-prompted segmenter would settle the powder and chair cases.
- **A dedicated, licensed shadow detector** in place of CLIPSeg, for sharper shadow edges and spotlit scenes.
- **Keep shadow colour** for tinted glass, by taking the ratio per colour channel instead of on brightness.

## Time and AI usage

**Hours spent:** about 4 hours in total, including planning, building with Claude Code, and reviewing the results.

I built this with Claude Code (Claude Opus). It asked me questions to settle the design, wrote the design doc and the plan, then wrote the code test-first. I approved each step and every commit. Gemini (Gemini 4 Neon, through the `agy` CLI) reviewed the finished code. Claude checked each of its 15 findings against the code. It fixed 8 with tests written first and rejected the rest, with reasons. A separate Claude reviewer that had not seen the work then read the whole branch. Its findings corrected two inaccurate claims in this README and led to pinning BiRefNet's model code. After that I added the benchmark, the soft shadow edges and the demo. Details are in [docs/ai-usage.md](docs/ai-usage.md).
