import numpy as np
import pytest
from PIL import Image

from bgswap.core import composite, estimate_foreground, load_image, parse_color

BLUE = (30, 144, 255)


# --- parse_color ---------------------------------------------------------

@pytest.mark.parametrize("s", ["#1e90ff", "1e90ff", "#1E90FF"])
def test_parse_color_six(s):
    assert parse_color(s) == BLUE


@pytest.mark.parametrize("s", ["#fff", "fff"])
def test_parse_color_three(s):
    assert parse_color(s) == (255, 255, 255)


@pytest.mark.parametrize("s", ["", "#12345", "red", "#ggg", "#1e90ff00"])
def test_parse_color_invalid(s):
    with pytest.raises(ValueError, match="invalid hex colour"):
        parse_color(s)


# --- load_image ----------------------------------------------------------

def test_load_exif_rotation(tmp_path):
    path = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90° clockwise to display
    Image.new("RGB", (20, 10), "red").save(path, exif=exif)
    img, _ = load_image(path)
    assert img.size == (10, 20)
    assert img.mode == "RGB"


def test_load_rgba(tmp_path):
    path = tmp_path / "a.png"
    im = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    im.putpixel((0, 0), (0, 0, 0, 0))
    im.save(path)
    img, notes = load_image(path)
    assert img.mode == "RGB"
    assert img.getpixel((0, 0)) == (255, 255, 255)
    assert any("transparency" in n for n in notes)


def test_load_grey(tmp_path):
    path = tmp_path / "g.png"
    Image.new("L", (4, 4), 128).save(path)
    img, _ = load_image(path)
    assert img.mode == "RGB"


# --- composite -----------------------------------------------------------

def _rand(h=8, w=8, seed=0):
    return np.random.default_rng(seed).random((h, w, 3), dtype=np.float32)


def test_composite_full_alpha_keeps_fg():
    fg = _rand()
    out = composite(fg, np.ones((8, 8), np.float32), BLUE)
    np.testing.assert_allclose(out, fg, atol=1e-6)


def test_composite_zero_alpha_is_colour():
    out = composite(_rand(), np.zeros((8, 8), np.float32), BLUE)
    np.testing.assert_allclose(out, np.broadcast_to(np.array(BLUE) / 255, out.shape), atol=1e-6)


def test_composite_shadow_darkens():
    shadow = np.full((8, 8), 0.5, np.float32)
    out = composite(_rand(), np.zeros((8, 8), np.float32), BLUE, shadow, strength=1.0)
    np.testing.assert_allclose(out, np.broadcast_to(np.array(BLUE) / 255 * 0.5, out.shape), atol=1e-6)


def test_composite_strength_zero_ignores_shadow():
    shadow = np.full((8, 8), 0.5, np.float32)
    out = composite(_rand(), np.zeros((8, 8), np.float32), BLUE, shadow, strength=0.0)
    np.testing.assert_allclose(out, np.broadcast_to(np.array(BLUE) / 255, out.shape), atol=1e-6)


# --- estimate_foreground -------------------------------------------------

def test_estimate_foreground_keeps_solid_pixels():
    rgb = _rand(64, 64)
    alpha = np.zeros((64, 64), np.float32)
    alpha[20:40, 20:40] = 1.0
    fg = estimate_foreground(rgb, alpha)
    assert fg.shape == rgb.shape and fg.dtype == np.float32
    assert fg.min() >= 0 and fg.max() <= 1
    np.testing.assert_allclose(fg[20:40, 20:40], rgb[20:40, 20:40], atol=1e-3)
