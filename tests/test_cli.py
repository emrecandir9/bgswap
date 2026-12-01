import numpy as np
import pytest
from PIL import Image

from bgswap import change_background
from bgswap.cli import main

BLUE = (30, 144, 255)


def _img(w=64, h=48, color=(200, 50, 50)):
    return Image.new("RGB", (w, h), color)


def _save(tmp_path, name="x.png", **kw):
    p = tmp_path / name
    _img(**kw).save(p)
    return p


# --- change_background ---------------------------------------------------

def test_change_background_shapes(fake_model):
    res = change_background(_img(), "#1e90ff", model="fake")
    assert res.image.size == (64, 48)
    assert res.image.getpixel((0, 0)) == BLUE
    assert res.alpha.shape == (48, 64)
    assert res.shadow is None
    assert res.info["model"] == "fake"
    assert {"device", "seconds", "warnings"} <= res.info.keys()


def test_no_subject_warns(empty_model):
    res = change_background(_img(), "#1e90ff", model="empty")
    pixels = np.asarray(res.image).reshape(-1, 3)
    assert (pixels == BLUE).all()
    assert "no subject found" in res.info["warnings"]


def test_large_image(fake_model):
    res = change_background(_img(4000, 3000), "#1e90ff", model="fake")
    assert res.image.size == (4000, 3000)


def test_load_notes_become_warnings(fake_model, tmp_path):
    p = tmp_path / "t.png"
    Image.new("RGBA", (20, 20), (255, 0, 0, 128)).save(p)
    res = change_background(p, "#1e90ff", model="fake")
    assert any("transparency" in w for w in res.info["warnings"])


# --- CLI -----------------------------------------------------------------

def test_cli_writes_default_output(fake_model, tmp_path):
    p = _save(tmp_path)
    assert main([str(p), "-c", "#1e90ff", "-m", "fake"]) == 0
    out = tmp_path / "x_bg.png"
    assert out.exists()
    assert Image.open(out).size == (64, 48)


def test_cli_output_dir_created(fake_model, tmp_path):
    a, b = _save(tmp_path, "a.png"), _save(tmp_path, "b.png")
    out = tmp_path / "out"
    assert main([str(a), str(b), "-c", "fff", "-m", "fake", "-o", str(out) + "/"]) == 0
    assert (out / "a_bg.png").exists() and (out / "b_bg.png").exists()


def test_cli_jpeg_output(fake_model, tmp_path):
    p = _save(tmp_path)
    out = tmp_path / "r.jpg"
    assert main([str(p), "-c", "#1e90ff", "-m", "fake", "-o", str(out)]) == 0
    assert Image.open(out).format == "JPEG"


def test_cli_bad_colour(tmp_path, capsys):
    p = _save(tmp_path)
    with pytest.raises(SystemExit) as e:
        main([str(p), "-c", "red"])
    assert e.value.code == 2
    assert "invalid hex colour" in capsys.readouterr().err


def test_cli_missing_file_continues(fake_model, tmp_path, capsys):
    good = _save(tmp_path, "good.png")
    code = main([str(tmp_path / "missing.jpg"), str(good), "-c", "#1e90ff", "-m", "fake"])
    err = capsys.readouterr().err
    assert code == 1
    assert "cannot open" in err
    assert "Traceback" not in err
    assert (tmp_path / "good_bg.png").exists()


def test_shadows_ratio_returns_map(fake_model):
    res = change_background(_img(), "#1e90ff", model="fake", shadows="ratio")
    assert res.shadow is not None and res.shadow.shape == (48, 64)


def test_cli_shadow_model_unavailable(fake_model, tmp_path, capsys):
    p = _save(tmp_path)
    assert main([str(p), "-c", "#1e90ff", "-m", "fake", "--shadows", "model"]) == 2
    err = capsys.readouterr().err
    assert "not available" in err and "Traceback" not in err


def test_cli_not_an_image(fake_model, tmp_path, capsys):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    assert main([str(bad), "-c", "#1e90ff", "-m", "fake"]) == 1
    assert "cannot open" in capsys.readouterr().err
