import numpy as np
from PIL import Image

from bgswap import models
from bgswap.cli import main
from bgswap.compare import compare


def _broken(monkeypatch):
    def load(device):
        raise RuntimeError("boom")

    monkeypatch.setitem(models.MODELS, "broken", load)
    models.get_model.cache_clear()


def test_grid_layout(fake_model, monkeypatch):
    _broken(monkeypatch)
    img = Image.new("RGB", (100, 50), (200, 50, 50))
    grid = compare(img, "#1e90ff", models=["fake", "broken"])
    # original + 2 tiles; tiles are 512 px tall, so 1024 px wide each (2:1 image)
    assert grid.height > 512
    assert grid.width >= 3 * 1024


def test_failed_model_tile_is_grey(fake_model, monkeypatch):
    _broken(monkeypatch)
    img = Image.new("RGB", (100, 50), (200, 50, 50))
    grid = np.asarray(compare(img, "#1e90ff", models=["fake", "broken"]))
    last_tile_centre = grid[grid.shape[0] // 2, -300]
    assert (last_tile_centre == (128, 128, 128)).all()


def test_cli_compare_writes_grid(fake_model, tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (64, 48), (200, 50, 50)).save(p)
    assert main([str(p), "-c", "#1e90ff", "--compare", "--models", "fake"]) == 0
    assert (tmp_path / "x_compare.png").exists()
