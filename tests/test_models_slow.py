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
