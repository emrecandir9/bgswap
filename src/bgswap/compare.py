"""Side-by-side grid: the original, then one tile per model, labelled with inference time."""
from PIL import Image, ImageDraw, ImageFont

from .core import change_background
from .models import MODELS

TILE_H = 512
LABEL_H = 32
GAP = 8


def _tile(img: Image.Image, label: str) -> Image.Image:
    w = round(img.width * TILE_H / img.height)
    tile = Image.new("RGB", (w, TILE_H + LABEL_H), "white")
    tile.paste(img.convert("RGB").resize((w, TILE_H)), (0, LABEL_H))
    ImageDraw.Draw(tile).text((6, 4), label, fill="black", font=ImageFont.load_default(size=20))
    return tile


def compare(
    image: Image.Image,
    color: str,
    shadows: str = "none",
    shadow_strength: float = 1.0,
    device: str = "auto",
    models: list[str] | None = None,
) -> Image.Image:
    """Run each model (default: all) on `image` and return one labelled grid."""
    tiles = [_tile(image, "original")]
    for name in models or list(MODELS):
        try:
            res = change_background(image, color, name, shadows, shadow_strength, device)
            tiles.append(_tile(res.image, f"{name}  {res.info['seconds']:.2f}s"))
        except Exception as e:  # one broken model should not stop the comparison
            grey = Image.new("RGB", image.size, (128, 128, 128))
            tiles.append(_tile(grey, f"{name}: {type(e).__name__}: {e}"[:70]))

    grid = Image.new("RGB", (sum(t.width for t in tiles) + GAP * (len(tiles) - 1), TILE_H + LABEL_H), "white")
    x = 0
    for t in tiles:
        grid.paste(t, (x, 0))
        x += t.width + GAP
    return grid
