"""Keep the subject's shadow.

Idea: a shadow is blocked light, so it *multiplies* the background.
1. Estimate the clean, shadow-free background B with a smooth fit.
2. shadow = 1 - (image brightness / B brightness), only outside the subject.
3. Keep only shadow regions that touch or are near the subject.

Method "ratio" (A) uses only that. Method "model" (B) multiplies it by a
shadow probability map from CLIPSeg prompted with "a shadow": the model says
*where* the shadow is, the ratio says *how dark* it is. Method "fdrnet" (C) does
the same with FDRNet, a model trained only to detect shadows.
"""
import functools

import cv2
import numpy as np

# Pixels with alpha below this count as background.
ALPHA_BG = 0.05
# Darkening below this is treated as noise (5%).
NOISE_FLOOR = 0.05
# Instead of cutting at NOISE_FLOOR (a visible step on soft shadow edges), darkening fades out
# linearly from FADE_HIGH down to FADE_LOW, within FADE_WIDTH (fraction of the diagonal) of a kept region.
FADE_LOW, FADE_HIGH, FADE_WIDTH = 0.02, 0.08, 0.02
# Background fit error (robust spread / mean brightness) above this = "not plain".
# Tuned on samples/: plain studio backdrops score 0.001-0.030, the busy street 0.046.
# Overlap: the wrinkled grey cloth behind hair_flyaway scores 0.048, so A skips it (B handles it).
MAX_RESIDUAL = 0.04
# Degree of the smooth background surface. 2 can't follow a studio vignette
# (full-body sample: 0.064); 4 starts to bend into soft shadows. 3 is the compromise.
POLY_DEGREE = 3
# Below this share of background pixels, there is too little to fit.
MIN_BG_FRACTION = 0.10
# Backdrops darker than this (mean brightness 0..1) are skipped: shadow / backdrop is noise there.
# Real shadow scenes in samples/ start at 0.20; the black-backdrop photo is 0.004.
MIN_BG_LUM = 0.1
# A shadow region is kept if it comes within this fraction of the subject's
# bounding-box diagonal from the subject.
NEAR_FACTOR = 0.5

_FIT_SIZE = 256  # the background fit runs on a copy this big (long side)
_TERMS = [(i, j) for i in range(POLY_DEGREE + 1) for j in range(POLY_DEGREE + 1 - i)]
# Ring around the subject's edge (fraction of the image diagonal) where pixels mix
# subject and background, so the ratio is unreliable there. Filled from outside.
EDGE_BAND = 0.004

# Method B: CLIPSeg (Apache-2.0), an open-vocabulary segmenter, prompted for shadows.
# Dedicated shadow detectors (SILT, SDDNet) have no licence and Drive/Baidu-only weights.
SHADOW_MODEL = "CIDAS/clipseg-rd64-refined"
SHADOW_PROMPT = "a shadow"
# CLIPSeg probability -> gate: below PROB_LOW is "not shadow", above PROB_HIGH fully trusted.
PROB_LOW, PROB_HIGH = 0.1, 0.4

# Method C: FDRNet (MIT), a dedicated shadow detector trained on SBU (everyday photos).
FDRNET_URL = "https://github.com/rayleizhu/FDRNet/releases/download/checkpoint/sbu_epoch_010.pt"
# Long side FDRNet runs at (rounded to a multiple of 32). It was trained at 400 px; 640 gives
# sharper shadow outlines on the samples and still runs in about 0.1 s on an M5.
FDRNET_SIZE = 640


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _design(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Polynomial terms x^i * y^j with i + j <= POLY_DEGREE (x, y in [0, 1])."""
    return np.stack([x**i * y**j for i, j in _TERMS], axis=-1)


def fit_background(rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Smooth, shadow-free estimate of the background.

    Returns (B, residual, bg_fraction): B is HxWx3 at full size, residual is how
    badly a smooth surface explains the background (0 = perfectly plain), and
    bg_fraction is the share of background pixels.
    """
    h, w = alpha.shape
    scale = _FIT_SIZE / max(h, w)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    small_a = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)

    # Background pixels, staying 2 px away from the subject's edge.
    subject = cv2.dilate((small_a >= ALPHA_BG).astype(np.uint8), np.ones((5, 5), np.uint8))
    bg = subject == 0
    bg_fraction = float((alpha < ALPHA_BG).mean())

    ys, xs = np.mgrid[0:sh, 0:sw]
    X = _design(xs / max(sw - 1, 1), ys / max(sh - 1, 1))
    lum = _luminance(small)

    coef = np.zeros((len(_TERMS), 3), np.float32)
    coef[0] = np.median(small[bg], axis=0) if bg.any() else 1.0
    kept = bg
    for _ in range(3):
        if kept.sum() < len(_TERMS):
            break
        coef, *_ = np.linalg.lstsq(X[kept], small[kept], rcond=None)
        fit_lum = _luminance(X @ coef)
        # Pixels clearly darker than the fit are probably shadow: leave them out.
        kept = bg & (lum >= fit_lum - 0.05)

    # Residual: robust spread (median absolute deviation) of background minus fit,
    # relative to brightness. Texture spreads every pixel; a shadow covering less
    # than half the background barely moves a median.
    fit_lum = _luminance(X @ coef)
    if bg.any():
        d = (lum - fit_lum)[bg]
        residual = float(np.median(np.abs(d - np.median(d))) / max(fit_lum[bg].mean(), 1e-3))
    else:
        residual = 1.0

    # Evaluate the polynomial at full resolution, one term at a time (no huge arrays).
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    B = np.zeros((h, w, 3), np.float32)
    for (i, j), c in zip(_TERMS, coef.astype(np.float32)):
        B += (x**i * y**j)[..., None] * c
    return np.clip(B, 1e-3, 1).astype(np.float32), residual, bg_fraction


def near_subject(shadow: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Keep only shadow regions that touch or come near the subject."""
    subject = alpha >= 0.5
    if not subject.any():
        return np.zeros_like(shadow)
    ys, xs = np.nonzero(subject)
    limit = NEAR_FACTOR * np.hypot(ys.max() - ys.min(), xs.max() - xs.min())

    regions = (shadow > NOISE_FLOOR).astype(np.uint8)
    _, labels = cv2.connectedComponents(regions, connectivity=8)
    dist = cv2.distanceTransform((~subject).astype(np.uint8), cv2.DIST_L2, 3)
    keep = np.unique(labels[(dist <= limit) & (regions > 0)])
    return shadow * np.isin(labels, keep[keep > 0])


def _fill_edge_band(shadow: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replace values on and near the subject (where pixels mix subject and background)
    with a smooth fill from the trustworthy background just outside (normalised blur).
    Keeps contact shadows under feet connected, without a dark ring around the subject."""
    h, w = alpha.shape
    r = max(3, round(EDGE_BAND * np.hypot(h, w)))
    band = cv2.dilate((alpha >= ALPHA_BG).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    known = (~band).astype(np.float32)
    sigma = 1.5 * r
    num = cv2.GaussianBlur(shadow.astype(np.float32) * known, (0, 0), sigma)
    den = cv2.GaussianBlur(known, (0, 0), sigma)
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0)
    return np.where(band, fill, shadow).astype(np.float32)


@functools.cache
def _clipseg(device: str):
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    processor = CLIPSegProcessor.from_pretrained(SHADOW_MODEL)
    model = CLIPSegForImageSegmentation.from_pretrained(SHADOW_MODEL).to(device).eval()
    return processor, model


def shadow_probability(rgb: np.ndarray, device: str) -> np.ndarray:
    """CLIPSeg's probability (HxW, 0..1) that each pixel is a shadow."""
    import torch
    from PIL import Image

    processor, model = _clipseg(device)
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    inputs = processor(text=[SHADOW_PROMPT], images=[img], return_tensors="pt").to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(**inputs).logits).reshape(352, 352).float().cpu().numpy()
    # CLIPSeg's map shows its 16 px patch grid; smooth it so the gate has no blocky edges.
    prob = cv2.GaussianBlur(prob, (0, 0), 6)
    h, w = rgb.shape[:2]
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


@functools.cache
def _fdrnet(device: str):
    import torch

    from .fdrnet import FDRNet

    ckpt = torch.hub.load_state_dict_from_url(FDRNET_URL, map_location="cpu", progress=False)
    model = FDRNet()
    model.load_state_dict(ckpt["net"])
    return model.to(device).eval()


def fdrnet_probability(rgb: np.ndarray, device: str) -> np.ndarray:
    """FDRNet's probability (HxW, 0..1) that each pixel is a shadow."""
    import torch

    h, w = rgb.shape[:2]
    scale = FDRNET_SIZE / max(h, w)
    sw, sh = (max(32, round(v * scale / 32) * 32) for v in (w, h))
    small = cv2.resize(np.clip(rgb, 0, 1).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        prob = torch.sigmoid(_fdrnet(device)(x))[0, 0].float().cpu().numpy()
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def compute_shadow(rgb, alpha, method: str, device: str = "cpu") -> tuple[np.ndarray | None, list[str]]:
    """Shadow strength map (HxW, 0..1) for the background, or None with a reason."""
    if method not in ("ratio", "model", "fdrnet"):
        raise ValueError(f"unknown shadow method {method!r}")

    B, residual, bg_fraction = fit_background(rgb, alpha)
    if bg_fraction < MIN_BG_FRACTION:
        return None, [f"too little background for shadows ({bg_fraction:.0%}); shadows skipped"]
    bg_lum = float(_luminance(B)[alpha < ALPHA_BG].mean())
    if bg_lum < MIN_BG_LUM:
        return None, [f"background too dark for shadows (brightness {bg_lum:.2f}); shadows skipped"]

    warnings = []
    darkening = np.clip(1 - _luminance(rgb) / _luminance(B), 0, 1)
    if method == "ratio":
        if residual > MAX_RESIDUAL:
            return None, [f"background not plain enough for shadows (residual {residual:.3f}); shadows skipped"]
    else:
        # B and C exist for harder backgrounds, so a busy one only warns.
        if residual > MAX_RESIDUAL:
            warnings.append(f"background not plain (residual {residual:.3f}); relying on the shadow model")
        prob = shadow_probability(rgb, device) if method == "model" else fdrnet_probability(rgb, device)
        gate = np.clip((prob - PROB_LOW) / (PROB_HIGH - PROB_LOW), 0, 1)
        darkening = darkening * gate

    shadow = _fill_edge_band(darkening, alpha) * (1 - alpha)
    # Which regions: those above the noise floor near the subject. How dark: a soft fade, not a cut.
    regions = (near_subject(shadow, alpha) > 0).astype(np.uint8)
    r = max(1, round(FADE_WIDTH * np.hypot(*alpha.shape)))
    regions = cv2.dilate(regions, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    faded = FADE_HIGH * np.clip((shadow - FADE_LOW) / (FADE_HIGH - FADE_LOW), 0, 1)
    shadow = np.where(shadow >= FADE_HIGH, shadow, faded) * regions
    shadow = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 2)
    return shadow.astype(np.float32), warnings
