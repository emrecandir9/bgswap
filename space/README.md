---
title: bgswap
emoji: 🎨
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Put a person or product on a flat colour background
---

# bgswap

Upload a photo of a person or a product, pick a colour, and get the same photo on a flat background of that colour. It can also keep the subject's shadow.

This Space runs on ZeroGPU, Hugging Face's shared free GPU: a GPU is attached only while a photo is processed. Hugging Face gives every visitor a small daily GPU allowance (enough for dozens of photos). BiRefNet and the shadow model are loaded at start-up; the other models download on first use, so their first run is slower.

Code, tests, benchmark and write-up: https://github.com/emrecandir9/bgswap

## How this Space is built

It contains only three things:
- `app.py`, a copy of `scripts/demo.py` from the repo;
- `requirements.txt`, which installs the `bgswap` package from GitHub at a fixed commit, with PyTorch 2.13 (the newest ZeroGPU supports);
- `samples/`, four of the repo's stock photos used as examples (credits in the repo's `samples/CREDITS.md`).
