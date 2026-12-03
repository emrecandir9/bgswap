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


def test_cli_accepts_fdrnet_shadows(fake_model, tmp_path, monkeypatch):
    import bgswap.shadows as S

    monkeypatch.setattr(S, "fdrnet_probability", lambda rgb, device: np.zeros(rgb.shape[:2], np.float32))
    assert main([str(_save(tmp_path)), "-c", "#fff", "-m", "fake", "--shadows", "fdrnet"]) == 0
    assert (tmp_path / "x_bg.png").exists()


def test_cli_not_an_image(fake_model, tmp_path, capsys):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    assert main([str(bad), "-c", "#1e90ff", "-m", "fake"]) == 1
    assert "cannot open" in capsys.readouterr().err


def test_shadow_strength_out_of_range(fake_model):
    with pytest.raises(ValueError, match="shadow_strength"):
        change_background(_img(), "#1e90ff", model="fake", shadows="ratio", shadow_strength=2.0)


def test_cli_shadow_strength_out_of_range(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main([str(_save(tmp_path)), "-c", "#fff", "--shadow-strength", "2"])
    assert e.value.code == 2


def test_pil_input_gets_same_loading(fake_model):
    res = change_background(Image.new("RGBA", (20, 20), (255, 0, 0, 128)), "#1e90ff", model="fake")
    assert any("transparency" in w for w in res.info["warnings"])


def test_no_subject_skips_shadows(empty_model, monkeypatch):
    import bgswap.shadows as S

    monkeypatch.setattr(S, "compute_shadow", lambda *a, **k: pytest.fail("shadows computed with no subject"))
    res = change_background(_img(), "#1e90ff", model="empty", shadows="model")
    assert res.shadow is None


def test_cli_output_without_suffix_is_a_folder(fake_model, tmp_path):
    p = _save(tmp_path)
    assert main([str(p), "-c", "#fff", "-m", "fake", "-o", str(tmp_path / "results")]) == 0
    assert (tmp_path / "results" / "x_bg.png").exists()


def test_cli_unknown_output_extension(tmp_path):
    with pytest.raises(SystemExit) as e:
        main([str(_save(tmp_path)), "-c", "#fff", "-o", str(tmp_path / "r.foo")])
    assert e.value.code == 2


@pytest.mark.parametrize("flags", [["-m", "biref"], ["--device", "gpu"], ["--compare", "--models", "fake,nope"]])
def test_cli_bad_choice_exits_before_running(fake_model, tmp_path, flags):
    with pytest.raises(SystemExit) as e:
        main([str(_save(tmp_path)), "-c", "#fff", *flags])
    assert e.value.code == 2


def test_cli_models_list_allows_spaces(fake_model, tmp_path):
    p = _save(tmp_path)
    assert main([str(p), "-c", "#fff", "--compare", "--models", "fake, fake"]) == 0


def test_unknown_shadow_method_raises_before_running(empty_model):
    with pytest.raises(ValueError, match="shadow"):
        change_background(_img(), "#1e90ff", model="empty", shadows="typo")


def test_cli_shadow_strength_not_a_number(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main([str(_save(tmp_path)), "-c", "#fff", "--shadow-strength", "abc"])
    assert e.value.code == 2
    assert "between 0 and 1" in capsys.readouterr().err


def test_cli_several_inputs_need_a_folder(fake_model, tmp_path):
    a, b = _save(tmp_path, "a.png"), _save(tmp_path, "b.png")
    with pytest.raises(SystemExit) as e:
        main([str(a), str(b), "-c", "#fff", "-m", "fake", "-o", str(tmp_path / "out.png")])
    assert e.value.code == 2


def test_cli_folder_name_with_a_dot(fake_model, tmp_path):
    p = _save(tmp_path)
    assert main([str(p), "-c", "#fff", "-m", "fake", "-o", str(tmp_path / "run.v1") + "/"]) == 0
    assert (tmp_path / "run.v1" / "x_bg.png").exists()


def test_cli_read_only_output_extension(tmp_path):
    with pytest.raises(SystemExit) as e:
        main([str(_save(tmp_path)), "-c", "#fff", "-o", str(tmp_path / "r.psd")])
    assert e.value.code == 2


def test_cli_compare_prints_load_warnings(fake_model, tmp_path, capsys):
    p = tmp_path / "t.png"
    Image.new("RGBA", (20, 20), (255, 0, 0, 128)).save(p)
    assert main([str(p), "-c", "#fff", "--compare", "--models", "fake"]) == 0
    assert "transparency" in capsys.readouterr().err


def test_cli_unavailable_device(tmp_path, monkeypatch, capsys):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as e:
        main([str(_save(tmp_path)), "-c", "#fff", "--device", "cuda"])
    assert e.value.code == 2
    assert "not available" in capsys.readouterr().err
