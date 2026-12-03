"""Image loading, colour parsing, edge clean-up and compositing.

Images move between functions as float32 numpy arrays in [0, 1]:
rgb is HxWx3, alpha and shadow are HxW.
"""
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

_HEX = re.compile(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})")


def parse_color(s: str) -> tuple[int, int, int]:
    """'#1e90ff', '1e90ff', '#fff' or 'fff' -> (r, g, b)."""
    m = _HEX.fullmatch(s.strip())
    if not m:
        raise ValueError(f"invalid hex colour: {s!r}")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def load_image(image) -> tuple[Image.Image, list[str]]:
    """Open a path (or take a PIL image) as RGB with EXIF rotation applied. Returns (image, notes)."""
    notes = []
    img = ImageOps.exif_transpose(image if isinstance(image, Image.Image) else Image.open(image))
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba)
        notes.append("input had transparency; flattened on white")
    return img.convert("RGB"), notes


def _blur_fusion(img, fg, bg, alpha, r):
    """One pass of Approximate Fast Foreground Colour Estimation (Forte & Pitié, 2021)."""
    a = alpha[..., None]
    blurred_a = cv2.blur(alpha, (r, r))[..., None]
    blurred_fg = cv2.blur(fg * a, (r, r)) / (blurred_a + 1e-5)
    blurred_bg = cv2.blur(bg * (1 - a), (r, r)) / ((1 - blurred_a) + 1e-5)
    fg = blurred_fg + a * (img - a * blurred_fg - (1 - a) * blurred_bg)
    return np.clip(fg, 0, 1), blurred_bg


def estimate_foreground(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Remove the old background's colour from semi-transparent edge pixels (hair, fabric)."""
    rgb = rgb.astype(np.float32)
    alpha = alpha.astype(np.float32)
    fg, bg = _blur_fusion(rgb, rgb, rgb, alpha, 90)
    fg, _ = _blur_fusion(rgb, fg, bg, alpha, 6)
    return fg.astype(np.float32)


def composite(fg, alpha, color, shadow=None, strength: float = 1.0) -> np.ndarray:
    """Put fg on a flat colour. shadow (0..1) darkens the new background."""
    bg = np.ones_like(fg) * (np.array(color, np.float32) / 255)
    if shadow is not None:
        bg = bg * (1 - strength * shadow)[..., None]
    a = alpha[..., None]
    return (a * fg + (1 - a) * bg).astype(np.float32)


@dataclass
class Result:
    image: Image.Image          # final picture
    alpha: np.ndarray           # HxW subject mask in [0, 1]
    shadow: np.ndarray | None   # HxW shadow strength in [0, 1], or None
    info: dict                  # model, device, seconds, warnings


def change_background(
    image: Image.Image | str | Path,
    color: str,
    model: str = "birefnet",
    shadows: str = "none",
    shadow_strength: float = 1.0,
    device: str = "auto",
) -> Result:
    """Put the subject of `image` on a flat `color` background."""
    from .models import get_device, get_model

    rgb_color = parse_color(color)
    if not 0 <= shadow_strength <= 1:
        raise ValueError(f"shadow_strength must be between 0 and 1, got {shadow_strength}")
    if shadows not in ("none", "ratio", "model", "fdrnet"):
        raise ValueError(f"unknown shadow method {shadows!r}")
    image, warnings = load_image(image)

    device = get_device(device)
    predict = get_model(model, device)  # loading is not timed
    start = time.perf_counter()
    alpha = predict(image)
    seconds = time.perf_counter() - start
    found = alpha.max() >= 0.05
    if not found:
        warnings.append("no subject found")

    rgb = np.asarray(image, np.float32) / 255
    shadow = None
    if shadows != "none" and found:
        from .shadows import compute_shadow

        shadow, shadow_warnings = compute_shadow(rgb, alpha, shadows, device)
        warnings += shadow_warnings

    fg = estimate_foreground(rgb, alpha)
    out = composite(fg, alpha, rgb_color, shadow, shadow_strength)
    out_img = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
    info = {"model": model, "device": device, "seconds": round(seconds, 3), "warnings": warnings}
    return Result(out_img, alpha, shadow, info)
