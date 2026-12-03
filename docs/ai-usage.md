# How AI tools were used

A running log, newest at the bottom.

## Planning and design (Claude Code, Opus)
- Read the challenge email and asked me questions to settle the decisions: interface (CLI + results notebook), test images (free stock), shadow methods (ratio method and a shadow-detection model, both tried), and models (several, not only the BiRefNet family).
- Wrote `docs/design.md`. A separate "builder check" agent read it cold and asked what it would need to guess; both of its questions were answered from the email and added to the doc.
- Wrote the step-by-step plan in `docs/plan.md`. I approved each step before code was written.

## Building (Claude Code, Opus)
- Claude writes the code task by task from the plan, tests first. I approve every commit.
- Claude also checked licences before adding anything. Shadow method B was planned around SILT or SDDNet, but both repos have no licence and host weights only on Google Drive / Baidu, so Claude proposed CLIPSeg (Apache-2.0) prompted with "a shadow" as the model, tested it in a throwaway spike first, then built it with tests.
- Claude looked at every result image itself (contact sheets) and changed the method when results were wrong: a dark halo around subjects, a background fit too stiff for studio vignettes, and blocky edges from CLIPSeg. Each change is in the commit history.

## Review (Gemini 4 Neon XHigh via `agy`, then Claude)
- Gemini got the full source of every file in `src/bgswap`, `tests`, the README and `pyproject.toml`, and was asked for correctness bugs, crashes, README claims that don't match the code, and weak tests. It returned 15 findings. Claude checked each one against the code before acting. For every fix, a test was written first and seen failing.
- **Accepted and fixed:**
  - A pure black backdrop made the shadow methods paint the whole new background black (fitted backdrop 0, ratio 0/0). Both methods now skip backdrops darker than 0.1. The value was chosen after measuring all 15 samples: real shadow scenes are 0.20 or brighter.
  - `--shadow-strength` accepted any number, and values above 1 wrapped around in the 8-bit conversion. It is now checked to be within 0..1 (CLI and API), and the output is clipped.
  - `-o results` (no extension) or `-o r.foo` crashed after inference. A path without an extension is now a folder, and an unknown extension stops before anything loads.
  - A bad `-m`, `--device` or `--models` name gave a traceback after loading. These are now checked up front (exit code 2). `--models "a, b"` with spaces works.
  - Images passed in as PIL objects skipped EXIF rotation and transparency flattening. They now go through the same loader as files.
  - With no subject found, the shadow model still ran. Shadows are now skipped.
  - No test covered foreground colour clean-up on semi-transparent edge pixels: a do-nothing version passed every test. Added a test, and checked that the do-nothing version now fails it. The busy-background shadow-model test now also checks that a shadow is found.
  - README: `pytest -m slow` runs only the slow tests, ISNet always runs on the CPU, and output formats follow the extension. Pillow is pinned to ≥10.1 (needed for the font call).
- **Rejected:**
  - 16-bit, float and CMYK inputs: not what product or portrait photos come as. It would add conversion code for a case no reviewer sample has.
  - Gemini also said deleting the CLIPSeg gate would pass the tests. That is wrong: `test_model_method_ignores_dark_non_shadow` fails without it.
  - Translucent subjects with peak alpha under 0.5 losing their shadow, tiny 10×10 images, 1×1025 images in `--compare`, and backgrounds made only of thin strips: these are edge cases far from real use, and each fix would add code.
  - Models staying in memory during `--compare`: all of them fit in 24 GB here, and freeing them would slow repeated runs.
  - A luminance-only background fit (faster): the current fit is already fast, and changing it would mean refactoring working code.
  - Duplicate file names in different folders overwriting each other, and `--compare` not printing warnings: minor, noted.
- **Model note:** the planned review model (`gemini-4-argon-high`) is no longer offered by `agy`, so I picked Gemini 4 Neon XHigh. Its first two runs failed: a wrong model id, then a denied tool call in headless mode. The file contents were then put into the prompt.

## Final review (a fresh Claude reviewer)
- A separate Claude agent that hadn't seen the work reviewed the whole branch against the design and plan. Verdict: ready with fixes, no critical issues.
- Fixed: the README described the flyaway-hair backdrop as "busy" when it is a plain wrinkled cloth that scores above the busy street. The plant box, then the README's first example, keeps part of a window-frame shadow. BiRefNet's remote code wasn't pinned. Claude also spotted, by looking at the image, that every model cuts a notch in the pot rim, which the reviewer had missed. The ratings were lowered to match.
- Seven minor findings were left open. Each is a small, self-contained change.

## Extra work I chose after the review
- After the review I chose three extras from Claude's suggestions: a measured mask benchmark, soft shadow edges and a small web demo.
- **Benchmark:** Claude found DIS5K and P3M-10K mirrors on Hugging Face that download without Google Drive, pinned their revisions, wrote the metrics test-first, and checked each model card for training overlap. That overlap is reported next to the numbers. Looking at the worst cases showed why BiRefNet-matting scores badly on objects.
- **Soft shadow edges:** the first test was invalid, because its fade was so gentle that the backdrop fit absorbed it and no shadow was found. Claude rebuilt it on a realistic soft edge, measured the old step (0.011 per pixel against a natural fade of 0.003), then fixed the code. Before re-running the notebook, it compared old and new outputs on six real photos.
- **Demo:** tested by calling the running server with Gradio's own client. That showed the results were served as lossy WebP, so they are now PNG.
- **Online demo:** a free Hugging Face Gradio Space on CPU turned out to need PRO (the API refused with 402), so nothing was paid for and the demo moved to ZeroGPU, which is free. ZeroGPU supports PyTorch up to 2.13, so the floor was lowered from 2.15 after the full test suite passed on 2.13. Testing every model on the live Space showed that ZeroGPU refuses a call when its reserved GPU time is larger than the visitor's remaining daily allowance. Compare mode reserved 180 s, more than an anonymous visitor gets in a day. All models now load at startup and calls reserve 20 s (40 s for compare).

## Shadow method C (FDRNet)
- I asked whether trying better shadow models was worth it. Claude grouped the known shadow failures by cause. A better detector could help with spotlit scenes and blurry edges. Busy backdrops break the background fit, which no detector fixes, and coloured shadows turn grey because only brightness is kept.
- Claude searched for shadow detectors with a usable licence and weights that download without Google Drive or Baidu, and checked each repo's licence and README through the GitHub API. Only FDRNet passed. SSIS turned out to be non-commercial, and DenseSR depends on a non-commercial depth model. The Hugging Face Hub had no shadow detectors.
- Claude ran FDRNet on six samples at three sizes before wiring it in, wrote the tests first (the existing method B tests now run for both models), then re-ran the notebook and rated every output by eye. FDRNet gives sharper outlines but rated below CLIPSeg (1 / 9 / 1 against 6 / 4 / 1), so it was added as an option and the docs say so.

## Final check before submission
- Two reviewers read the whole repo: a fresh Claude agent, and Gemini (Orchestrator Argon through `agy`, with every file pasted into the prompt). Claude checked each finding against the code, the notebook and the licence pages before acting.
- **Fixed:**
  - The README's speed table came from an older run and no longer matched the notebook's saved one. It now uses the notebook's numbers, and the speed claims no longer rank InSPyReNet as the fastest.
  - The hours figure was from before the extras.
  - ISNet's weights are Apache-2.0, not MIT.
  - A missing LICENSE, and missing credits for the DIS5K and P3M-10K images in the benchmark figures.
  - Small contradictions between the README, decisions.md and the notebook.
  - CLI edge cases, each with a test written first: a non-number `--shadow-strength`, `-o file.png` with several inputs, a folder name containing a dot, read-only image formats such as `.psd`, a `--device` the machine doesn't have, and load warnings dropped in `--compare`. A typo in `shadows=` now raises before the model runs.
- **Rejected:** Gemini's corrections of the Forte & Pitié year (the blur-fusion paper is from 2021), BiRefNet's download size (the pinned weights are 424 MB) and BEN2's licence (MIT on both GitHub and Hugging Face).
