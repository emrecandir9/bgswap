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
  - Models staying in memory during `--compare`: all 6 fit in 24 GB here, and freeing them would slow repeated runs.
  - A luminance-only background fit (faster): a refactor of working code, not a bug.
  - Duplicate file names in different folders overwriting each other, and `--compare` not printing warnings: minor, noted.
- **Model note:** the planned review model (`gemini-4-argon-high`) is no longer offered by `agy`, so I picked Gemini 4 Neon XHigh. Its first two runs failed: a wrong model id, then a denied tool call in headless mode. The file contents were then put into the prompt.
