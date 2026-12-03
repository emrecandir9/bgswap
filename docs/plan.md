# bgswap Implementation Plan

The task-by-task build plan Claude Code wrote from [design.md](design.md) and followed, one commit per task after my approval. It is kept as written, so file names and some details differ from the final code; [decisions.md](decisions.md) lists what changed. The checkboxes are left as written: every task was done, and Task 6 used CLIPSeg instead of SILT.

**Goal:** A CLI (`uv run bgswap photo.jpg --color "#1e90ff"`) that puts a person or product on a flat hex-colour background. It has a choice of segmentation models, a side-by-side compare mode, and two ways to keep the subject's shadow, plus a results notebook.

**Architecture:** One small Python package under `src/bgswap/`. `core.py` loads images and composites. `models.py` is a dict of model loaders, each returning `predict(img) -> alpha`. `shadows.py` holds the background fit and shadow methods A and B. `compare.py` builds the grid, and `cli.py` is argparse. Images move between functions as float32 numpy arrays in [0,1].

**Tech Stack:** Python 3.12, uv, PyTorch (MPS/CUDA/CPU), transformers (BiRefNet), ben2, transparent-background (InSPyReNet), rembg (ISNet, ONNX), OpenCV, Pillow, numpy, pytest, Jupyter.

**Spec:** `docs/design.md`

## Global Constraints

- Runs from one command: `uv run bgswap ...`. No Hugging Face token and no manual weight downloads.
- Device order is `cuda` > `mps` > `cpu`, with a `--device` override. Set `os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")` before torch is imported.
- Output is at the input's original resolution. PNG by default, JPEG if the output path ends in `.jpg`/`.jpeg`.
- Models load lazily: the default path never imports or downloads the other models.
- Plain functions and dicts, no class hierarchies. The code must be easy to edit live in a call.
- Model weights never go in git. Samples are resized small, except one large image of 8 MB or less.
- RMBG‑2.0 is excluded (gated, non-commercial). Keep at least one non-BiRefNet model working.
- Shadow method B is time-boxed to about 3 hours. If it fails, `--shadows model` must give a clear "not available" error, and the failure is written up.
- **Commits:** before every commit, Claude shows me the staged files and the proposed message, and commits only after my yes. Claude never pushes without asking me.
- Keep a running log in `docs/ai-usage.md`, and track hours (work started 2026-12-01, about 20:00).

## Review Focus

1. **The model finds no subject** (alpha is all near 0): output is the plain colour, with the warning `"no subject found"` in `info`. Test in Task 2.
2. **Very large input** (for example 4000×3000): finishes without running out of memory. The shadow fit runs on a downscaled copy, and everything else is plain numpy at full size. Test in Task 2 (fake model) and Task 4 (shadows).
3. **Missing or non-image input file:** the CLI prints `error: cannot open <path>`, exits with code 1, and shows no traceback. Other inputs in the same run still process. Test in Task 2.
4. **The output folder doesn't exist,** or there are several inputs with `-o out/`: the folder is created and each file is written as `out/<name>_bg.png`. Test in Task 2.
5. **The subject fills the frame** (background under 10%) with `--shadows ratio`: shadows are skipped with a warning and no crash. Test in Task 4.

---

### Task 1: Project setup and core image helpers

**Files:**
- Create: `pyproject.toml`, `.python-version` (`3.12`), `src/bgswap/__init__.py`, `src/bgswap/core.py`, `tests/test_core.py`, `docs/ai-usage.md`

**Interfaces:**
- Produces (in `core.py`):
  - `parse_color(s: str) -> tuple[int, int, int]`. Raises `ValueError(f"invalid hex colour: {s!r}")`.
  - `load_image(path) -> tuple[PIL.Image.Image, list[str]]`. Returns an RGB image with EXIF rotation applied, plus notes. RGBA is flattened on white with the note `"input had transparency; flattened on white"`. L and P are converted to RGB.
  - `estimate_foreground(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray`: HxWx3 float32 in [0,1].
  - `composite(fg, alpha, color: tuple[int,int,int], shadow: np.ndarray | None = None, strength: float = 1.0) -> np.ndarray`

- [ ] **Step 1:** Create `pyproject.toml` (project `bgswap`, `requires-python = ">=3.11"`, `[project.scripts] bgswap = "bgswap.cli:main"`, src layout, dev group with `pytest`). Start with only these dependencies: `numpy`, `pillow`, `opencv-python-headless`. Add a pytest marker `slow`, and set `addopts = "-m 'not slow'"`. Create `docs/ai-usage.md` with a heading and a first entry: planning and design done with Claude Code (brainstorming, a design doc reviewed by a builder-check agent).
- [ ] **Step 2: Write the failing tests** in `tests/test_core.py`:
  ```python
  @pytest.mark.parametrize("s", ["#1e90ff", "1e90ff", "#1E90FF"])
  def test_parse_color_six(s): assert parse_color(s) == (30, 144, 255)
  @pytest.mark.parametrize("s", ["#fff", "fff"])
  def test_parse_color_three(s): assert parse_color(s) == (255, 255, 255)
  @pytest.mark.parametrize("s", ["", "#12345", "red", "#ggg", "#1e90ff00"])
  def test_parse_color_invalid(s):
      with pytest.raises(ValueError, match="invalid hex colour"): parse_color(s)

  def test_load_exif_rotation(tmp_path):   # 20x10 image saved with EXIF Orientation=6
      img, _ = load_image(path); assert img.size == (10, 20) and img.mode == "RGB"
  def test_load_rgba(tmp_path):            # RGBA, fully transparent pixel at (0,0)
      img, notes = load_image(path); assert img.mode == "RGB"
      assert img.getpixel((0, 0)) == (255, 255, 255); assert any("transparency" in n for n in notes)
  def test_load_grey(tmp_path):            # mode "L"
      img, _ = load_image(path); assert img.mode == "RGB"

  def test_composite_full_alpha_keeps_fg():      # alpha=1 -> output == fg
  def test_composite_zero_alpha_is_colour():     # alpha=0, no shadow -> output == (30,144,255)/255
  def test_composite_shadow_darkens():           # alpha=0, shadow=0.5, strength=1 -> colour*0.5
  def test_composite_strength_zero_ignores_shadow():  # shadow=0.5, strength=0 -> colour
  def test_estimate_foreground_keeps_solid_pixels():
      # random rgb, alpha = 1 in a 20x20 block: fg == rgb inside the block (atol 1e-3); shape/range ok
  ```
- [ ] **Step 3:** Run `uv run pytest tests/test_core.py -v`. Expected: FAIL (import errors).
- [ ] **Step 4:** Implement the four functions in `core.py`. `load_image` uses `ImageOps.exif_transpose`. `composite` follows `new_bg = color/255 * (1 - strength*shadow)[...,None]` and `out = a*fg + (1-a)*new_bg`. `estimate_foreground` uses blur-fusion (Forte & Pitié 2021), two passes, radius 90 then 6:
  ```python
  def _blur_fusion(img, fg, bg, alpha, r):
      a = alpha[..., None]
      blurred_a = cv2.blur(alpha, (r, r))[..., None]
      blurred_fga = cv2.blur(fg * a, (r, r))
      blurred_fg = blurred_fga / (blurred_a + 1e-5)
      blurred_b1a = cv2.blur(bg * (1 - a), (r, r))
      blurred_bg = blurred_b1a / ((1 - blurred_a) + 1e-5)
      fg = blurred_fg + a * (img - a * blurred_fg - (1 - a) * blurred_bg)
      return np.clip(fg, 0, 1), blurred_bg
  # estimate_foreground: fg, bg = _blur_fusion(img, img, img, alpha, 90); fg, _ = _blur_fusion(img, fg, bg, alpha, 6)
  ```
- [ ] **Step 5:** Run `uv run pytest -v`. Expected: all PASS.
- [ ] **Step 6:** Claude asks me to approve the commit `Add project setup and core image helpers` (pyproject, core, tests, ai-usage) and commits on my yes.

### Task 2: Default model, `change_background`, and the CLI

**Files:**
- Create: `src/bgswap/models.py`, `src/bgswap/cli.py`, `tests/test_cli.py`, `tests/conftest.py`, `tests/test_models_slow.py`
- Modify: `src/bgswap/core.py` (add `Result`, `change_background`), `src/bgswap/__init__.py` (export `change_background`), `pyproject.toml` (add `torch`, `torchvision`, `transformers`, `timm`, `kornia`, `einops`)

**Interfaces:**
- Consumes: Task 1 functions.
- Produces:
  - `models.py`: `Predictor = Callable[[PIL.Image.Image], np.ndarray]`. It returns alpha as HxW float32 in [0,1] **at the input's size**.
  - `MODELS: dict[str, Callable[[str], Predictor]]`, mapping a name to a loader that takes a device.
  - `get_device(name: str = "auto") -> str`.
  - `get_model(name: str, device: str) -> Predictor`, cached with `functools.cache`. Unknown name: `ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")`.
  - `core.py`: `@dataclass Result(image: PIL.Image.Image, alpha: np.ndarray, shadow: np.ndarray | None, info: dict)`.
  - `change_background(image: PIL.Image.Image | str | Path, color: str, model: str = "birefnet", shadows: str = "none", shadow_strength: float = 1.0, device: str = "auto") -> Result`. `info` keys: `model`, `device`, `seconds` (inference only), `warnings: list[str]`.
  - `cli.py`: `main(argv: list[str] | None = None) -> int`.

- [ ] **Step 1: Write the failing tests.** `tests/conftest.py` has a fixture `fake_model` that monkeypatches `MODELS["fake"]` to a loader returning a predictor. That predictor gives alpha = 1 in the centre half of the image, 0 elsewhere. Also add a fixture `empty_model` (all zeros). Tests in `tests/test_cli.py`:
  ```python
  def test_change_background_shapes(fake_model):        # 64x48 image -> res.image.size == (64,48); corner pixel == colour
  def test_no_subject_warns(empty_model):               # whole image == colour; "no subject found" in res.info["warnings"]
  def test_large_image(fake_model):                     # 4000x3000 completes; res.image.size == (4000,3000)
  def test_cli_writes_default_output(fake_model, tmp_path):   # main([str(p), "-c", "#1e90ff", "-m", "fake"]) == 0; tmp_path/"x_bg.png" exists
  def test_cli_output_dir_created(fake_model, tmp_path):      # two inputs, -o tmp_path/"out"/ -> both out/<name>_bg.png exist
  def test_cli_jpeg_output(fake_model, tmp_path):             # -o r.jpg -> file opens as JPEG
  def test_cli_bad_colour(tmp_path, capsys):                  # "-c red" -> SystemExit code 2, "invalid hex colour" in stderr
  def test_cli_missing_file_continues(fake_model, tmp_path, capsys):
      # inputs [missing.jpg, good.png] -> returns 1, "cannot open" in stderr, good_bg.png exists, no "Traceback"
  ```
  In `tests/test_models_slow.py`, mark with `@pytest.mark.slow`: `test_birefnet_runs`. A synthetic 300×200 image (white background, dark filled circle in the middle) gives alpha of shape (200,300), values in [0,1], centre > 0.5, corner < 0.5.
- [ ] **Step 2:** Run `uv run pytest -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `models.py` with `get_device`, `get_model`, and a `birefnet` loader. It uses `AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)`, `eval()`, float32, and preprocessing of resize to 1024×1024 plus ImageNet normalisation. It takes `model(x)[-1].sigmoid()` and resizes the alpha back to the input size with bilinear interpolation. Also register `birefnet-matting` here (same loader, repo `ZhengPeng7/BiRefNet-matting`), using a small helper `_birefnet(repo)`.
- [ ] **Step 4:** Implement `change_background` in `core.py`. Steps: load (if a path; its notes go into `info["warnings"]`) → `get_model` (load time not counted) → predict (timed into `info["seconds"]`) → warn `"no subject found"` if `alpha.max() < 0.05` → shadows (for now, `"none"` only; anything else raises `NotImplementedError` until Task 4) → `estimate_foreground` → `composite` → `Result`.
- [ ] **Step 5:** Implement `cli.py` with argparse. Flags exactly as in design §5.1 (`--compare` is accepted but errors with "not implemented yet" until Task 3). Output naming: `<stem>_bg.png` next to the input. If `-o` ends with `/` or is an existing folder, or there are several inputs, treat it as a folder. Catch `OSError` / `PIL.UnidentifiedImageError` per input: print `error: cannot open <path>` to stderr, continue, and finally return 1. Print any warnings as `warning: ...`. Print `wrote <path> (<model>, <device>, <seconds>s)` per file.
- [ ] **Step 6:** Run `uv run pytest -v`, then `uv run pytest -m slow -v`. Expected: all PASS. The first slow run downloads BiRefNet (about 900 MB).
- [ ] **Step 7:** Manual check: `uv run bgswap <any photo> -c "#1e90ff"` writes a sensible image. Look at it.
- [ ] **Step 8:** Claude asks me to approve the commit `Add BiRefNet model, change_background API and CLI` and commits on my yes.

### Task 3: Sample images

**Files:**
- Create: `samples/*.jpg`, `samples/CREDITS.md`, `scripts/fetch_samples.py` (only if any image is too big to commit)

- [ ] **Step 1:** Using the built-in browser, find 10–15 free-licence images on Unsplash and Pexels that cover design §5.7. That means flyaway hair, curly hair, sheer or lace fabric, white on white, dark on dark, a glass product, **at least 3 shadow images** (soft studio, hard sun, shadow from another nearby object), a busy background, a small subject, multiple people, and one 5000+ px image.
- [ ] **Step 2:** Claude shows me the list (file name, source page, licence, approximate size) and downloads only after my yes.
- [ ] **Step 3:** Resize everything except the large image to about 1600 px on the long side, JPEG quality 90. Name each by case, for example `hair_flyaway.jpg`, `shadow_soft_shoe.jpg`. Write `samples/CREDITS.md` (file → photographer, page URL, licence).
- [ ] **Step 4:** Run `uv run bgswap samples/*.jpg -c "#1e90ff" -o out/` and look at the results. Write first observations in a scratch note for the notebook.
- [ ] **Step 5:** Claude asks me to approve the commit `Add stock sample images with credits` and commits on my yes.

### Task 4: Shadow method A (ratio)

**Files:**
- Create: `src/bgswap/shadows.py`, `tests/test_shadows.py`
- Modify: `src/bgswap/core.py` (call `compute_shadow`), `src/bgswap/cli.py` (enable `--shadows ratio`)

**Interfaces:**
- Consumes: alpha from Task 2.
- Produces (in `shadows.py`):
  - `fit_background(rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, float, float]`. Returns `(B, residual, bg_fraction)`: `B` is HxWx3 at full size, `residual` is the normalised fit error, and `bg_fraction` is the share of pixels with alpha < 0.05.
  - `near_subject(shadow: np.ndarray, alpha: np.ndarray) -> np.ndarray`
  - `compute_shadow(rgb, alpha, method: str, device: str = "cpu") -> tuple[np.ndarray | None, list[str]]`, with method `"ratio"` or `"model"`.
  - Constants at the top of the file, all tuned in Step 6: `ALPHA_BG = 0.05`, `NOISE_FLOOR = 0.05`, `MAX_RESIDUAL`, `MIN_BG_FRACTION = 0.10`, `NEAR_FACTOR` (distance as a fraction of the subject bounding-box diagonal).

- [ ] **Step 1: Write the failing tests.** Synthetic scene helper `make_scene(noise=0.0)`: 200×300 image, horizontal gradient background 0.6→0.8, subject square alpha=1 (rows 60–140, cols 100–160, colour 0.2). Ellipse **E** (centre row 135, col 200, radii 12×40) darkened ×0.6, touching the square's lower right. A far blob **F** (rows 10–30, cols 260–290) darkened ×0.5. Optional uniform noise of ±`noise`.
  ```python
  def test_ratio_finds_subject_shadow():   # mean(shadow[E]) > 0.3
  def test_ratio_clean_elsewhere():        # mean(shadow[bg & ~dilate(E,3px) & ~F]) < 0.02
  def test_ratio_drops_far_shadow():       # mean(shadow[F]) < 0.02   (near_subject filter)
  def test_fit_ignores_shadow():           # B inside E within 0.05 of the true gradient value
  def test_busy_background_skips():        # make_scene(noise=0.3): shadow is None, any("not plain" in w)
  def test_subject_fills_frame_skips():    # alpha=1 on 95% of pixels: shadow is None, any("too little background" in w)
  def test_large_image_shadow():           # 3000x4000 scene upscaled: compute_shadow finishes, shape matches
  ```
- [ ] **Step 2:** Run `uv run pytest tests/test_shadows.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `fit_background`. Downscale to 256 px on the long side. Background pixels are `alpha < ALPHA_BG`. Fit per channel `c0 + c1 x + c2 y + c3 x² + c4 xy + c5 y²` (x, y normalised to [0,1]) with `np.linalg.lstsq`. Repeat 3 times, each time dropping pixels whose luminance is more than 0.05 below the fit. `residual` is the std of luminance minus the fit on the kept pixels, divided by the mean fit luminance. Evaluate the polynomial at full resolution for `B`.
- [ ] **Step 4:** Implement the ratio method and `near_subject`. Ratio: luminance is `0.299R + 0.587G + 0.114B`, `shadow = clip(1 - L/L_B, 0, 1) * (1 - alpha)`, then zero below `NOISE_FLOOR`, then a Gaussian blur with sigma 2 px. `near_subject`: threshold the shadow at `NOISE_FLOOR` and take connected components (`cv2.connectedComponents`). Keep a component if its minimum distance to the subject (`cv2.distanceTransform` on `alpha < 0.5`) is ≤ `NEAR_FACTOR * bbox_diagonal`. `compute_shadow` returns a warning and None when `bg_fraction < MIN_BG_FRACTION` ("too little background") or `residual > MAX_RESIDUAL` ("background not plain"). `"model"` raises `NotImplementedError("shadow model not available")` until Task 6.
- [ ] **Step 5:** Wire it into `change_background` and the CLI. Run `uv run pytest -v`. Expected: all PASS.
- [ ] **Step 6:** Tune the constants on the shadow samples and the busy sample: `uv run bgswap samples/shadow_*.jpg samples/busy_*.jpg -c "#1e90ff" --shadows ratio -o out/`. Look at each result. Write the final values, and why, in a comment above the constants. They also go in the README later.
- [ ] **Step 7:** Claude asks me to approve the commit `Add ratio shadow method with plain-background check` and commits on my yes.

### Task 5: Other models and compare mode

**Files:**
- Create: `src/bgswap/compare.py`, `tests/test_compare.py`
- Modify: `src/bgswap/models.py`, `src/bgswap/cli.py`, `pyproject.toml`, `tests/test_models_slow.py`

**Interfaces:**
- Consumes: `MODELS`, `get_model`, `change_background`.
- Produces: `compare(image: PIL.Image.Image, color: str, shadows: str = "none", shadow_strength: float = 1.0, device: str = "auto", models: list[str] | None = None) -> PIL.Image.Image`. The grid has the original first, then one tile per model, labelled `"<name>  <seconds>s"`. A failed model's tile shows `"<name>: <error>"` on grey.

- [ ] **Step 1:** Add the loaders, each with lazy imports inside the loader:
  - `ben2`: `BEN_Base.from_pretrained("PramaLLC/BEN2")` from `ben2` (git dependency `ben2 @ git+https://github.com/PramaLLC/BEN2.git`). `model.inference(img)` returns RGBA, so take channel A as float. Check the licence first.
  - `inspyrenet`: `transparent_background.Remover(mode="base", device=device)`, then `remover.process(img, type="map")`, then the grey channel as float.
  - `isnet`: `rembg.new_session("isnet-general-use")`, then `rembg.remove(img, session=s, only_mask=True)`.
  After each one, run `uv sync`. If a dependency conflict can't be fixed in about 30 minutes, drop that model, note why in `docs/ai-usage.md` (the decisions log), and move on.
- [ ] **Step 2:** Extend `tests/test_models_slow.py` with the same synthetic-circle check parametrised over every name in `MODELS` except `fake`. Run `uv run pytest -m slow -v`. Expected: PASS for each kept model.
- [ ] **Step 3: Write the failing test** `tests/test_compare.py::test_grid_layout`, using the `fake_model` fixture plus a second fake model that raises `RuntimeError("boom")`. With `models=["fake", "broken"]`, the grid's width is 3 tiles, and the call doesn't raise.
- [ ] **Step 4:** Implement `compare.py` (tiles scaled to 512 px tall, labels drawn with `ImageDraw` default font). Enable `--compare` in the CLI to write `<stem>_compare.png`. Run `uv run pytest -v`. Expected: PASS.
- [ ] **Step 5:** Manual check: `uv run bgswap samples/hair_flyaway.jpg -c "#1e90ff" --compare`. Look at the grid.
- [ ] **Step 6:** Claude asks me to approve the commit `Add BEN2, InSPyReNet, ISNet models and compare mode` (split into one commit per model if I prefer) and commits on my yes.

### Task 6: Shadow method B (model), time-boxed to about 3 hours

**Files:**
- Create: `src/bgswap/shadow_model/` (minimal vendored inference code, plus its `LICENSE` and `SOURCE.md` with the repo URL and commit)
- Modify: `src/bgswap/shadows.py`, `tests/test_shadows.py`, `pyproject.toml` (if needed: `gdown`, `omegaconf`)

**Interfaces:**
- Produces: `shadows.py` → `shadow_probability(rgb: np.ndarray, device: str) -> np.ndarray` (HxW in [0,1]). `compute_shadow(..., method="model")` returns `(1 - ratio) * M`, weighted by `(1 - alpha)`, passed through `near_subject`. With "model", a high residual adds the warning `"background not plain"` but does **not** skip.

- [ ] **Step 1:** Note the start time. Check the SILT repo (`github.com/cralence/silt`): the licence, where the weights are (prefer the EfficientNet-B3 SBU checkpoint), and the minimal files needed for inference. If the licence forbids vendoring, or the weights can't be fetched automatically (gdown on a public Drive file is fine), try SDDNet (`github.com/rmcong/SDDNet_ACMMM23`) instead.
- [ ] **Step 2: Write the failing test** `test_model_method_on_sample` (marked `slow`): on `samples/shadow_soft_*.jpg`, `compute_shadow(method="model")` returns an array with max > 0.2, and no `"not available"` warning.
- [ ] **Step 3:** Vendor the inference code and implement `shadow_probability`, with weights downloaded on first use into `~/.cache/bgswap/`. Run the slow test.
- [ ] **Step 4:** Compare A and B visually on all shadow samples and the busy sample. Save the observations for the notebook.
- [ ] **Step 5 (if the time box runs out):** stop. Keep `NotImplementedError("shadow model not available: <one-line reason>")`, caught in the CLI as a clean error. Write what was tried and why it failed in `docs/ai-usage.md` and in the notebook's failure list.
- [ ] **Step 6:** Claude asks me to approve the commit `Add shadow-detection model method (SILT)` (or `Document failed attempt at shadow model method`) and commits on my yes.

### Task 7: Results notebook

**Files:**
- Create: `notebooks/results.ipynb`
- Modify: `pyproject.toml` (dev group: `jupyter`, `matplotlib`)

- [ ] **Step 1:** Build the notebook with the sections in design §5.9, in order. (1) A compare grid per sample, plus a table of inference seconds per model on this machine (M5). (2) Alpha zooms on hair and edges for the best two models. (3) Shadows: original | none | A | B, with shadow maps. (4) The failure list (image, model or method, what broke, likely why). (5) The chosen default model and why.
- [ ] **Step 2:** Execute and save the outputs: `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb`. Expected: completes with no errors. Check the file size stays reasonable (under about 15 MB; downscale displayed images if needed).
- [ ] **Step 3:** Claude asks me to approve the commit `Add results notebook` and commits on my yes.

### Task 8: README, review, clean-clone check

**Files:**
- Create: `README.md`
- Modify: `docs/ai-usage.md`

- [ ] **Step 1:** Write `README.md`. Include the one-command run (`uv run bgswap samples/shadow_soft_shoe.jpg -c "#1e90ff" --shadows ratio`), the flags, a few result images, decisions with reasons (linking `docs/design.md`), the tuned shadow constants, known failures, next steps (a ground-truth benchmark, for example on DIS5K or P3M), hours spent, and an AI-usage summary.
- [ ] **Step 2:** Run a Gemini review: `agy -p "<review task naming every file in src/bgswap and tests>" --model gemini-4-argon-high --mode plan < /dev/null`, run from the repo folder. Decide on each point. Record what was accepted or rejected and why in `docs/ai-usage.md`, and fix the accepted points.
- [ ] **Step 3:** Clean-clone check: `git clone . <scratchpad>/clone && cd <scratchpad>/clone && uv run bgswap samples/<shadow sample> -c "#1e90ff" --shadows ratio` works, and `uv run pytest -v` passes.
- [ ] **Step 4:** Claude asks me to approve the commit `Add README and AI usage log` and commits on my yes. Then Claude asks me whether to create the GitHub repo (public) and push.
