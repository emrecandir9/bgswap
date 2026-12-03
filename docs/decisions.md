# Decisions

The original design, written before any code, is in [design.md](design.md). This page lists the decisions as they stand now and what changed during the build. Each change has its own commit.

## Main decisions

- **CLI plus a results notebook.** The CLI runs in one command, and the notebook shows the comparison. An API server would add setup without showing anything more. A small Gradio page came later as an extra, for the online demo.
- **Several models behind one registry.** The brief asks to compare models, and every model is wrong on a different image. Each model in [models.py](../src/bgswap/models.py) is a loader that returns `predict(image) -> alpha`, so adding one is a single function. They load lazily, so you only download what you use.
- **Licences.** BiRefNet, BEN2 and InSPyReNet (`transparent-background`) are MIT licensed. ISNet runs through `rembg` (MIT), and its weights come from the DIS repo (Apache-2.0). Of the shadow models, CLIPSeg is Apache-2.0 and FDRNet is MIT. RMBG-2.0 is left out because it is gated and non-commercial, so it would need a Hugging Face login.
- **BiRefNet as the default.** It had no failures in the by-eye check, has the cleanest fine edges (hair, net fabric), scored best in the [measured benchmark](benchmark.md), and is what the brief suggested.
- **Three shadow methods, all kept.** A needs no model and is exact on plain backdrops. B costs a second model (about 0.6 GB) but handles the cases A gets wrong. C swaps CLIPSeg for FDRNet, a dedicated shadow detector, which gives sharper outlines but more false shadows. No method wins everywhere, so the user picks. B is the one to use when A is not enough. Details are in [shadows.md](shadows.md).
- **Skip rather than guess.** When the background is too busy or too small, method A returns no shadow and a warning.
- **Free stock photos only**, with credits, so the repo can be public.
- **BiRefNet's model code is pinned.** It loads with `trust_remote_code`, which runs Python code from its Hugging Face repo, so [models.py](../src/bgswap/models.py) pins the exact revision I tested. A change upstream can't break or alter the default model.

## Reading the benchmark

The numbers are in [benchmark.md](benchmark.md).

- BiRefNet has the lowest MAE and edge error on every set (tied with BiRefNet-matting on portrait MAE). InSPyReNet comes second overall and has the best overlap on the complex objects, but on portraits BiRefNet-matting and BEN2 score ahead of it.
- BiRefNet-matting only works well on portraits. There it scores close to BiRefNet, but it collapses on objects (IoU 0.53 on simple objects). It makes solid things partly see-through, the same behaviour that helped on glass, and it sometimes picks the wrong object (in the worst simple-object case it keeps the whole box instead of the watch).
- Some models were trained on these datasets. BiRefNet was trained on DIS5K's training split and validated on its test splits, so its object scores are optimistic. BEN2 and ISNet were also trained on DIS5K, and BiRefNet-matting on P3M-10K. On portraits BiRefNet matches BiRefNet-matting on MAE and is slightly better at the edges (0.032 against 0.038), although only the matting model was trained on P3M.

## What changed during the build

- **CLIPSeg instead of a dedicated shadow detector.** SILT and SDDNet were the plan, but neither repo has a licence, and their weights are only on Google Drive or Baidu. CLIPSeg is licensed and downloads by itself.
- **FDRNet added as method C, next to CLIPSeg.** A later search for licensed shadow detectors found FDRNet (ICCV 2021). It is MIT licensed, its weights are a GitHub release, and it needs only `efficientnet-pytorch`. Its network is copied into the package with its licence rather than installed, because the repo is not a package. The others were ruled out: no licence (SILT, SDDNet, MTMT, FSDNet), non-commercial (SSIS), Detectron2 plus Google Drive weights (LISA), weights only on Baidu (Detect-AnyShadow, AdapterShadow), and a non-commercial depth model inside (DenseSR, a shadow-removal model). On the samples, C rated 1 good / 9 flawed / 1 failed against B's 6 / 4 / 1, so it was added as an option and B stays the recommended choice.
- **Background fit raised from degree 2 to degree 3.** Degree 2 could not follow a studio vignette, so a plain studio photo scored as busy (0.064, above the busy street's 0.046). Degree 4 started to absorb real soft shadows.
- **Busy-background score switched from the standard deviation to the median spread (MAD).** The standard deviation barely separated a noisy backdrop from a plain one.
- **Edge-band fill.** Mixed pixels at the subject's edge read as shadow and drew a dark halo. Shadow values in a thin ring around the subject are now filled in from outside the ring.
- **`--models`** was added so `--compare` can run a subset.
- **Soft shadow edges.** Darkening below 5% used to be cut to zero, which turned soft shadow edges into a speckled step (the plant box). It now fades out linearly between 8% and 2%. Which shadows are kept didn't change.
- **A measured benchmark** was added after the final review, to back the by-eye results with numbers.
- **An online demo** on a free Hugging Face ZeroGPU Space. How it is set up is in [space/README.md](../space/README.md).
- **After the Gemini review:** skip shadows on very dark backdrops (a pure black one painted the whole new background black), check the CLI flags before any model loads, treat an `-o` path without an extension as a folder, give PIL images the same EXIF and transparency handling as files, and skip shadow work when no subject is found.
