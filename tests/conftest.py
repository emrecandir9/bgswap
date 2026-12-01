import numpy as np
import pytest

from bgswap import models


def _register(monkeypatch, name, predict):
    monkeypatch.setitem(models.MODELS, name, lambda device: predict)
    models.get_model.cache_clear()


@pytest.fixture
def fake_model(monkeypatch):
    """'fake' model: alpha = 1 in the centre half of the image, 0 elsewhere."""

    def predict(img):
        w, h = img.size
        a = np.zeros((h, w), np.float32)
        a[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
        return a

    _register(monkeypatch, "fake", predict)
    yield "fake"
    models.get_model.cache_clear()


@pytest.fixture
def empty_model(monkeypatch):
    """'empty' model: finds nothing."""
    _register(monkeypatch, "empty", lambda img: np.zeros(img.size[::-1], np.float32))
    yield "empty"
    models.get_model.cache_clear()
