"""Real-model smoke tests. They download weights, so they only run with `pytest -m slow`."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from bgswap.models import get_device, get_model

MODEL_NAMES = ["birefnet", "birefnet-matting", "ben2", "inspyrenet", "isnet"]


def _circle_image():
    img = Image.new("RGB", (300, 200), "white")
    ImageDraw.Draw(img).ellipse((100, 50, 200, 150), fill=(40, 40, 40))
    return img


@pytest.mark.slow
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_runs(name):
    alpha = get_model(name, get_device())(_circle_image())
    assert alpha.shape == (200, 300)
    assert alpha.dtype == np.float32
    assert 0 <= alpha.min() and alpha.max() <= 1
    assert alpha[100, 150] > 0.5
    assert alpha[5, 5] < 0.5


@pytest.mark.slow
@pytest.mark.parametrize("method", ["model", "fdrnet"])
def test_model_shadows_skip_spilled_powder(method):
    """Jar on marble: BiRefNet drops the spilled powder, so the ratio method calls it shadow.
    The shadow models should not (powder sits in the right-centre of the image)."""
    from bgswap.core import load_image
    from bgswap.shadows import compute_shadow

    img, _ = load_image("samples/shadow_soft_jar_marble.jpg")
    rgb = np.asarray(img, np.float32) / 255
    alpha = get_model("birefnet", get_device())(img)
    h, w = alpha.shape
    powder = (slice(int(0.55 * h), int(0.8 * h)), slice(int(0.6 * w), int(0.8 * w)))
    ratio, _ = compute_shadow(rgb, alpha, "ratio")
    model, warnings = compute_shadow(rgb, alpha, method, get_device())
    assert model.max() > 0.2  # it still finds the jar's cast shadow
    assert model[powder].mean() < 0.5 * ratio[powder].mean()
