"""Image loading, colour parsing, edge clean-up and compositing.

Images move between functions as float32 numpy arrays in [0, 1]:
rgb is HxWx3, alpha and shadow are HxW.
"""
import re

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


def load_image(path) -> tuple[Image.Image, list[str]]:
    """Open an image as RGB with EXIF rotation applied. Returns (image, notes)."""
    notes = []
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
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
