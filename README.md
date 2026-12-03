# bgswap

Give it a photo of a person or a product and a hex colour. It returns the same photo on a flat background of that colour, and can keep the subject's shadow.

A live demo runs at [huggingface.co/spaces/emrecandir9/bgswap](https://huggingface.co/spaces/emrecandir9/bgswap), with nothing to install. It uses Hugging Face's free shared GPU (ZeroGPU), so each visitor gets a few minutes of GPU time per day, at about a second per photo.

![three photos before and after: a full-body model on red, a man in a white shirt on purple, and four glass bottles on blue](docs/images/hero.jpg)

Original and result for three sample photos, each labelled with its flags. The model keeps her shadow on the studio floor (`--shadows model`), the white shirt is cut out cleanly from a white backdrop, and the glass bottles keep their long cast shadows (`--shadows ratio`), though the coloured light in those shadows turns grey.

## Run it

You need [uv](https://docs.astral.sh/uv/). Then:

```bash
uv run bgswap samples/shadow_bag_yellow.jpg -c "#1e90ff" --shadows ratio
```

This writes `samples/shadow_bag_yellow_bg.png`. The first run installs the dependencies (PyTorch and about 130 packages; on Linux with CUDA that is several GB) and downloads the model weights, about 450 MB for BiRefNet. All five models plus the two shadow models come to about 3 GB.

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
uv run bgswap photo.jpg -c "#1e90ff" --shadows fdrnet   # keep the shadow, method C
uv run bgswap a.jpg b.jpg c.jpg -c "f5f5dc" -o out/     # several files into a folder
uv run bgswap photo.jpg -c "#fff" --compare             # every model side by side, one grid
```

| flag | what it does |
|---|---|
| `-c, --color` | background colour, `#1e90ff`, `1e90ff` or `fff` (required) |
| `-m, --model` | `birefnet` (default), `birefnet-matting`, `ben2`, `inspyrenet`, `isnet` |
| `--shadows` | `none` (default), `ratio` (method A), `model` (method B) or `fdrnet` (method C) |
| `--shadow-strength` | 0 to 1, how much of the shadow to keep (default 1) |
| `--compare` | run every model and write `<name>_compare.png` |
| `--models` | which models `--compare` runs, e.g. `birefnet,ben2` |
| `--device` | `auto` (default), `cuda`, `mps` or `cpu`. ISNet always runs on the CPU (ONNX Runtime) |
| `-o, --output` | output file (one input) or folder. A path without an extension is a folder. The format follows the extension (`.png`, `.jpg`, ...) |

A file that can't be opened is reported and skipped, and the other files still run. A bad colour, model, device (including one this machine doesn't have), strength or output path stops before anything loads. With several inputs, `-o` must be a folder.

From Python:

```python
from bgswap import change_background
res = change_background("photo.jpg", "#1e90ff", shadows="ratio")
res.image.save("out.png")       # also res.alpha, res.shadow, res.info (model, device, seconds, warnings)
```

The web page behind the online demo also runs locally (how the Space is built: [space/README.md](space/README.md)):

```bash
uv run --group demo python scripts/demo.py     # then open http://127.0.0.1:7860
```

## How it works

1. **Mask.** A segmentation model gives an alpha mask, from 0 (background) to 1 (subject), with soft values on hair and glass.
2. **Clean edge colours.** Edge pixels are a mix of subject and old background, so a blonde strand on a grey wall stays a little grey. Blur-fusion foreground estimation (Forte & Pitié, 2021) removes the old colour before compositing.
3. **Shadow (optional).** Measure how much darker each background pixel is than the backdrop without the shadow, and darken the new colour by the same amount.
4. **Composite.** `background = colour × (1 − strength × shadow)`, then `out = alpha × foreground + (1 − alpha) × background`.

There are three shadow methods:

- **A (`ratio`)** fits a smooth surface to the backdrop and needs no extra model. It is exact on plain, light backdrops and keeps no shadow, with a warning, when the backdrop is busy.
- **B (`model`)** adds CLIPSeg, prompted with "a shadow", to decide which dark areas are shadow. Dark objects are not kept, and it copes with darker or split backdrops. Try it first when A is not enough.
- **C (`fdrnet`)** works like B but uses [FDRNet](https://github.com/rayleizhu/FDRNet), a model trained only to detect shadows. It gives sharper shadow outlines, but on the samples it kept more dark things that are not shadows and missed soft shadows, so it rated below B.

The details, tuned constants and per-photo results are in [docs/shadows.md](docs/shadows.md).

On the jar photo below, method A keeps the spilled powder and the marble veins as a dark smudge. Method B keeps only the jar's cast shadow. Method C keeps a sharper, fuller cast shadow, plus a few powder grains.

![no shadow and methods A, B and C on the jar photo, with the shadow maps of B and C](docs/images/shadows_jar.jpg)

## Results

The full results are in [notebooks/results.ipynb](notebooks/results.ipynb), saved with its outputs so you can read it without running anything. It runs every model and all three shadow methods on the 15 stock photos in [samples/](samples/CREDITS.md), each chosen for a hard case: hair, glass, sheer fabric, white on white, a dark scene, a busy street, and hard and soft shadows. I rated every output by eye as good, flawed or failed.

| model | good / flawed / failed (15 images) | median seconds per image (M5) |
|---|---|---|
| birefnet (default) | 11 / 4 / 0 | 1.67 |
| inspyrenet | 11 / 4 / 0 | 2.08 |
| birefnet-matting | 10 / 4 / 1 | 3.95 |
| ben2 | 10 / 5 / 0 | 2.90 |
| isnet | 7 / 5 / 3 | 1.21 |

The times are from the notebook's last full run. They vary a lot between runs on this laptop, and in earlier runs InSPyReNet was faster than BiRefNet. Only ISNet is reliably the fastest.

Fifteen photos are too few to measure accuracy, so `uv run python scripts/benchmark.py` also scores every model against ground-truth masks on 75 images from three public test sets: DIS5K TE1 (simple objects), DIS5K TE4 (complex shapes) and P3M-500-NP (portraits). It downloads about 1.4 GB of test data into the Hugging Face cache. Per-set tables are in [docs/benchmark.md](docs/benchmark.md).

| model | MAE ↓ | IoU ↑ | edge MAE ↓ |
|---|---|---|---|
| birefnet | **0.009** | **0.947** | **0.047** |
| inspyrenet | 0.015 | 0.936 | 0.061 |
| ben2 | 0.016 | 0.922 | 0.073 |
| isnet | 0.017 | 0.930 | 0.075 |
| birefnet-matting | 0.059 | 0.706 | 0.150 |

MAE is the mean alpha error over the whole image, IoU is the mask overlap, and edge MAE is the error only near the true outline and on soft pixels.

![the five models on the glass bottle photo; only birefnet-matting makes the glass see-through](docs/images/compare_glass.jpg)

- BiRefNet tied for first by eye and scored best in the benchmark, so it stays the default. Its object scores are somewhat optimistic, because it was trained on DIS5K's training split.
- BiRefNet-matting is the only model that makes glass see-through (above), but it also makes solid objects partly transparent, so it scores worst overall.
- InSPyReNet ties BiRefNet by eye, with softer edges. BEN2 was the only strong model to keep the chair under a seated model (ISNet kept it too, with a stray streak). ISNet is the weak baseline.

## Known failures

- Method A treats a dark object on the floor as shadow (the jar's spilled powder). Method B fixes this case.
- Methods B and C fail on spotlit scenes: everything outside the spotlight counts as shadow.
- Method C keeps some dark things that are not shadows (powder grains, the rail where a wall meets the floor) and misses soft shadows.
- Coloured shadows from tinted glass come out grey, because only the darkening is kept.
- Very faint shadows are mostly lost.
- What counts as the subject depends on the model: spilled powder and a chair under a person are kept by some models and dropped by others. No flag lets the user choose yet.
- All five models cut a notch where a white pot rim meets a sunlit white wall.

The full list, with the photos involved, is in [docs/shadows.md](docs/shadows.md#known-failures) and section 4 of the notebook.

## Decisions

- A CLI plus a results notebook, because the CLI runs in one command and the notebook shows the comparison.
- Five models behind one registry, each a single loader function, loaded only when used. BiRefNet, BEN2 and InSPyReNet are MIT licensed and the ISNet weights are Apache-2.0. Of the shadow models, CLIPSeg is Apache-2.0 and FDRNet is MIT. RMBG-2.0 is left out because it is gated and non-commercial.
- Three shadow methods, all kept, because none wins on every photo. B is the one to use when A is not enough.
- On a busy backdrop method A drops the shadow and prints a warning. A clean cut-out is better than a grey smear.
- BiRefNet's remote model code is pinned to the revision I tested.

The reasoning, the benchmark caveats and what changed during the build are in [docs/decisions.md](docs/decisions.md). The original design is in [docs/design.md](docs/design.md).

## Code layout

```
src/bgswap/
  core.py      load image, colour parsing, foreground estimation, composite, change_background()
  models.py    the five segmentation models, one loader each
  shadows.py   shadow methods A, B and C
  fdrnet.py    the FDRNet shadow detector, copied from its repo (MIT)
  compare.py   the side-by-side grid
  metrics.py   MAE, IoU and edge MAE against a ground-truth mask
  cli.py       command line
scripts/       benchmark.py (measured benchmark), demo.py (web page)
tests/         fast tests with a fake model, plus slow tests with the real ones
notebooks/     results.ipynb
samples/       15 stock photos and their credits
docs/          decisions, shadow details, benchmark, original design and plan, AI usage log
```

## Next steps

- A bigger benchmark, and one for shadows. 75 images is enough to rank the models but not to separate close ones. Shadows have no ground truth yet: pasting cut-outs onto backdrops with known shadows would give one.
- Let the user choose the subject. A text- or click-prompted segmenter would settle the powder and chair cases.
- Combine B and C: CLIPSeg's map to decide which regions are shadow, FDRNet's for their sharp edges. Spotlit scenes still need a different approach.
- Keep shadow colour for tinted glass, by taking the ratio per colour channel instead of on brightness.

## Licence

MIT, see [LICENSE](LICENSE). The sample photos, model weights and benchmark data keep their own licences and terms: [samples/CREDITS.md](samples/CREDITS.md), the Decisions section above and [docs/benchmark.md](docs/benchmark.md).

## Time and AI usage

**Hours spent:** about 6 hours over two days: 4 on the core tool (planning, building with Claude Code and reviewing the results) and 2 on the extras (benchmark, online demo and shadow method C).

I built this with Claude Code (Claude Opus). It asked me questions to settle the design, wrote the design doc and the plan, and then wrote the code test-first, with my approval at each step and on every commit. When the core tool worked, Gemini (Gemini 4 Neon, through the `agy` CLI) reviewed the code. Claude checked its 15 findings against the code, fixed 8 of them with tests written first and rejected the rest with reasons. A second, fresh Claude reviewer then read the whole branch, which corrected two claims in this README and led to pinning BiRefNet's model code. After that I added the benchmark, soft shadow edges, the demo and shadow method C (FDRNet). Details are in [docs/ai-usage.md](docs/ai-usage.md).
