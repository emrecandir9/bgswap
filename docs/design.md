# Design: `bgswap`, background change with shadow keeping

Date: 2026-12-01 · Deadline: 2026-12-03 · Task 1 of the Modelia AI internship coding challenge

This is the design as written before any code. Some of it changed during the build (the shadow model, the background fit, and the benchmark and web demo that were first non-goals). The README's [Decisions](../README.md#decisions) section lists each change.

## 1. Intent and why

Build a tool that takes a photo of a person or a product and a hex colour, and returns the same photo on a flat background of that colour. An option keeps the subject's own shadow on the new colour.

The reviewers say what they look at:

1. Does it run, and does it handle hard cases?
2. The decisions made, and why.
3. How clearly results are reported, including what didn't work.
4. Commit history, and how AI tools were used.

The spec, quoted in full from the challenge email:

> Build something that takes an image of a person or a product and a background colour (hex), and returns the same image on that background.
> - Segmentation: use BiRefNet or anything you think works better.
> - Add a parameter to keep the subject's shadows on the new colour.
> - Deliver a GitHub repo we can run: an API, a CLI or a notebook, whichever you prefer. Include a README showing how to run it in one command.
>
> That's the whole spec. Make the decisions you need and write them down.

Submission: reply to the email with the repo link by **December 3**, and note roughly how many hours were spent and how AI tools were used. A 45-minute call follows: present the work, then make a small change to the code together.

So the target is a tool that runs from one command, reports where it fails, and has a visible trail of decisions. Polish matters less than these. In the follow-up call I present the work and change the code live, so the code has to stay small and easy to change.

## 2. Goals, non-goals, anti-goals

**Goals**
- A CLI that runs from one command with `uv` on macOS (Apple GPU), Linux (CUDA) or CPU only.
- Several segmentation models behind one flag, **including models outside the BiRefNet family**, and a compare mode that shows them side by side.
- `--shadows` with two methods: **A** (ratio, no extra model) and **B** (shadow-detection model, then A's ratio for strength).
- A results notebook: a model comparison on 10–15 hard stock images, A vs B on the shadow images, timings, and a list of failures.
- README with the one-command run, decisions, results summary, hours spent, and AI usage.
- Small, meaningful commits from the first one.

**Non-goals**
- Web API, web UI, Docker.
- Training or fine-tuning any model.
- A quantitative benchmark with ground-truth masks (listed under "next steps" in the README).
- Background images or gradients. Flat colour only, as the spec says.
- Video.

**Anti-goals** (these would count as failure even if it technically works)
- The reviewer's one command fails: a gated model, a manual weight download, or a Mac-only path.
- Shadows that add dark smudges where there was no shadow (texture mistaken for shadow) with no warning.
- Fake shadows drawn from the mask, presented as "kept" shadows.
- Over-engineered code: plugin systems, config files, class hierarchies the call can't edit in a few minutes.
- Hiding failures. Negative results go in the report.

## 3. Constraints

- **Time:** about 2 days. Track hours in the README.
- **Machine:** Apple M5, 24 GB RAM, about 23 GB free disk. Model weights add up to roughly 3–4 GB, so keep only what's used.
- **Reviewer's machine is unknown:** auto-pick the device (`cuda` > `mps` > `cpu`), with a `--device` override. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` inside the code so unsupported MPS ops fall back to CPU instead of crashing.
- **No logins:** every model must download without a Hugging Face token. This is why RMBG‑2.0 is excluded (gated, non-commercial licence). The README says so.
- **Licences:** prefer MIT/Apache. Check licences before vendoring any code (SILT, BEN2).
- **Test images:** free stock only (Unsplash, Pexels), credited in `samples/CREDITS.md`.

- **Schedule (my call):** the email gives no time of day for December 3, so plan to finish the tool, tests and notebook by the end of **December 2**, and keep December 3 for README polish, a clean-clone test run and submission.
- **Repo and git (my call):** a local git repo from the first commit, with small commits throughout. I create and push the GitHub repo only when I'm ready, since local history is kept either way. Model weights never go in git (they live in the Hugging Face / package caches). Sample images are resized to keep the repo small, except the one deliberately large image, which stays under about 8 MB.

## 4. Approaches considered

### Shadows
| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | **Ratio method.** Estimate the clean, shadow-free background and divide the photo by it. Darker means shadow. | No extra model, physically sensible (a shadow is blocked light, so it multiplies). Weak on busy or textured backgrounds. | **Built, default.** |
| B | **Shadow-detection model** (SILT, fallback SDDNet) finds *where* the shadow is; A's ratio gives *how dark*. | More robust on textured backgrounds. Research code, extra weights, may break on a Mac. | **Built, time-boxed to ~3 h.** If it can't run cleanly, it becomes a documented negative result and the tool ships with A. |
| C | Draw a drop shadow from the mask. | Reliable, but it invents a shadow instead of keeping the real one. | **Rejected.** Mentioned in the README. |

I chose to build both A and B.

### Interface
CLI plus a results notebook (my choice). An API and a Gradio UI were rejected as extra code and failure points for this deadline. The notebook is where results are shown.

### Models
I wanted an option to try different models, not only the BiRefNet family. Chosen set:

| `--model` | Family | Source | Why |
|---|---|---|---|
| `birefnet` (default) | BiRefNet | `ZhengPeng7/BiRefNet` via `transformers` (`trust_remote_code`) | The spec's suggestion, MIT, strong |
| `birefnet-matting` | BiRefNet | `ZhengPeng7/BiRefNet-matting` | Softer alpha for hair and sheer fabric |
| `ben2` | BEN2 | `PramaLLC/BEN2` | Often reported as best on hair |
| `inspyrenet` | InSPyReNet | `transparent-background` package | Different architecture, good at high resolution |
| `isnet` | ISNet / U²-Net line | `rembg` (`isnet-general-use`, ONNX) | Classic, fast, light baseline |

If one of the non-default models can't be installed cleanly alongside the others (dependency conflict, broken package), drop it, note why in the README, and keep at least one non-BiRefNet model. The default model must always work.

## 5. Design

### 5.1 What the user runs
```bash
uv run bgswap photo.jpg --color "#1e90ff"                       # default model, no shadows
uv run bgswap photo.jpg --color "#1e90ff" --shadows ratio       # method A
uv run bgswap photo.jpg --color "#1e90ff" --shadows model       # method B
uv run bgswap photo.jpg --color "#1e90ff" --model ben2
uv run bgswap photo.jpg --color "#1e90ff" --compare             # grid of all models, labelled with run time
uv run bgswap a.jpg b.jpg c.png --color "#fff" -o out/          # several inputs
```

Flags:
- `--color/-c` (required): `#1e90ff`, `1e90ff`, `#fff`, `fff`. Anything else gives a clear error.
- `--model/-m`: one of the names above. Default `birefnet`.
- `--shadows`: `none` (default), `ratio`, `model`.
- `--shadow-strength`: 0–1, default 1.0. Scales the kept darkening.
- `--compare`: run every model and write one grid image.
- `--device`: `auto` (default), `cuda`, `mps`, `cpu`.
- `-o/--output`: a file path (one input) or a folder. Default: next to the input as `<name>_bg.png`, or `<name>_compare.png` for `--compare`.

Output is PNG by default, at the **input's original resolution**. If the output path ends in `.jpg`, write JPEG.

### 5.2 Python API (used by the notebook and the CLI)
```python
from bgswap import change_background
res = change_background(image, "#1e90ff", model="birefnet", shadows="ratio", shadow_strength=1.0)
res.image   # PIL image, final result
res.alpha   # float32 HxW in [0,1]
res.shadow  # float32 HxW shadow strength in [0,1], or None
res.info    # dict: model, device, seconds, warnings (e.g. "background not plain, shadows skipped")
```
The notebook uses `alpha` and `shadow` to show intermediate maps.

### 5.3 Pipeline
1. **Load:** open with PIL, apply EXIF rotation, convert to RGB. If the input has transparency, flatten it onto white first and say so in `info`. Greyscale and palette images are converted to RGB.
2. **Segment:** the model's `predict(rgb) -> alpha` runs at its native size (1024 for BiRefNet). The alpha is resized back to the original size with bilinear interpolation.
3. **Shadows (optional):** see 5.4. Produces `shadow` in [0,1].
4. **Clean edges:** estimate the true foreground colour where alpha is between 0 and 1, so the old background's tint doesn't leak into hair and edges. Use the blur-fusion approximation (Forte & Pitié, "Approximate Fast Foreground Colour Estimation"): a few `cv2.blur` passes, no numba.
5. **Composite:** `new_bg = color * (1 - shadow_strength * shadow)`, then `out = alpha * fg + (1 - alpha) * new_bg`.

### 5.4 Shadow methods

**Shared step: clean-background estimate `B`.**
- Background pixels are those with `alpha < 0.05`.
- Fit a smooth model of the background: a degree-2 2D polynomial per colour channel, fitted with least squares on a downscaled image (about 256 px on the long side). This captures studio gradients and vignettes.
- Make the fit robust: repeat 2–3 times, each time dropping pixels much darker than the current fit. Those are probably shadow, so they shouldn't pull the estimate down.

**Plain-background check.** Using the pixels kept in the final fit, measure how well the polynomial explains the background (normalised residual). If the background is too busy, or less than about 10% of the image is background, skip shadows, add a warning to `info`, and print it in the CLI. Thresholds are set by testing on the sample images and written in the README.

**Method A (ratio).**
- `ratio = luminance(image) / luminance(B)`, clipped to [0,1]. `shadow = 1 - ratio`.
- Only in background pixels, weighted by `(1 - alpha)`.
- Remove noise: values below a small threshold (about 0.05) become 0, then a light blur.
- **Keep only the subject's shadow:** keep shadow regions that touch or are near the subject (connected components within a distance tied to the subject's size). Shadows from other objects are dropped. This applies to B too.

**Method B (model).**
- Run the shadow detector on the image to get a shadow probability map `M`.
- `shadow = (1 - ratio) * M`, using the same `B`, the same background-only weighting, and the same "near the subject" filter.
- The plain-background check is relaxed for B. B exists to cope with textured backgrounds, so B warns but doesn't skip.
- Candidate order: SILT (ICCV 2023, public weights, EfficientNet backbone via `timm`), then SDDNet (ACM MM 2023). Vendor only the minimal inference code, with the licence and source noted. Weights should download automatically on first use (from a URL in code). If the weights are only on Google Drive or Baidu, B is not runnable by reviewers in one command: document it and treat B as a notebook-only experiment.
- **Time box: ~3 hours.** Past that, stop, write up what happened as a negative result, and keep `--shadows model` returning a clear "not available" error.

### 5.5 Compare mode
Runs every available model on the image with the same colour and shadow setting. Writes one grid: the original first, then one tile per model, labelled with the model name and run time in seconds. Model load time is excluded from the label: timing is the inference only. If a model fails to load, its tile shows the error text and the rest still render.

### 5.6 Code layout (kept small on purpose)
```
pyproject.toml          # uv project, [project.scripts] bgswap = "bgswap.cli:main"
README.md
src/bgswap/
  __init__.py           # exports change_background
  cli.py                # argparse
  core.py               # load image, parse colour, edges, composite, change_background()
  models.py             # dict: name -> loader function returning predict(rgb) -> alpha
  shadows.py            # background fit, plain check, method A, method B glue
  shadow_model/         # vendored minimal SILT (or SDDNet) inference, with its LICENSE
notebooks/results.ipynb
samples/                # 10–15 stock images + CREDITS.md
tests/
docs/design.md          # this file
docs/ai-usage.md        # log of how AI tools were used
```
Models are plain functions in a dict, not classes. Each model is loaded lazily, on first use, so the default path doesn't import or download the others.

### 5.7 Test images (free stock, about 10–15)
Cover at least: flyaway hair, curly hair, sheer or lace fabric, white garment on a white background, dark on dark, a glass or transparent product, a product with a clear floor shadow (at least 3 shadow images: soft studio shadow, hard sun shadow, a shadow from another object nearby), a busy background, a small subject, a very large image (5000+ px), multiple people.

Extra synthetic cases for code checks (not stock): a PNG with transparency, a greyscale image, a photo with an EXIF rotation tag.

### 5.8 Tests
Fast unit tests that need no model download:
- colour parsing (valid and invalid);
- compositing with a synthetic alpha;
- method A on a synthetic image (grey gradient background, a square subject, a darkened ellipse beside it): the recovered shadow lines up with the ellipse, and nothing appears elsewhere;
- the plain-background check flags a noise-textured background;
- EXIF rotation, RGBA and greyscale inputs load correctly.

One slow smoke test runs the default model end to end on one sample (marked so it can be skipped).

### 5.9 Results notebook
1. A model comparison grid per sample image, plus a table of inference time per model on this machine.
2. Alpha maps zoomed on hair and edges, for the best two models.
3. Shadows: original | no shadows | A | B, for each shadow image, with the shadow map shown.
4. A failure list: what broke, on which image, and the likely cause.
5. The final choice of default model, with the reason.

Pre-run outputs are saved in the notebook so reviewers can read it without running it.

### 5.10 Reporting
The README covers: the one-command run, flags, decisions with reasons (short, linking here), a results summary with a few images, known failures, hours spent, and AI usage (summary, with details in `docs/ai-usage.md`: Claude Code for planning, design and coding, plus any Gemini review, and what was accepted or rejected).

## 6. Left open until implementation
- Exact thresholds (alpha cut-off, noise floor, plain-check limit, "near the subject" distance). Set them on the sample images and write the values in the README.
- Grid layout and label styling for `--compare`.
- Exact dependency pins, and the Python version (3.11 or 3.12, whichever every chosen model installs on).
- Whether ISNet goes through `rembg` or directly through ONNX, depending on which installs cleaner.
- Commit granularity: small and meaningful, one logical step per commit.
