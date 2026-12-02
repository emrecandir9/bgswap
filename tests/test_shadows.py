import cv2
import numpy as np
import pytest

from bgswap.shadows import compute_shadow, fit_background

H, W = 200, 300


def _masks():
    yy, xx = np.mgrid[0:H, 0:W]
    subject = np.zeros((H, W), bool)
    subject[60:140, 100:160] = True
    # E: the subject's own shadow, touching the square's lower right
    ellipse = (((yy - 135) / 12) ** 2 + ((xx - 200) / 40) ** 2 <= 1) & ~subject
    # F: a shadow far from the subject (cast by something else)
    far = np.zeros((H, W), bool)
    far[10:30, 260:290] = True
    return subject, ellipse, far


def make_scene(noise=0.0, seed=0):
    """Grey gradient background, dark square subject, its shadow E and an unrelated far shadow F."""
    subject, ellipse, far = _masks()
    bg = np.tile(np.linspace(0.6, 0.8, W, dtype=np.float32), (H, 1))
    if noise:
        bg = bg + np.random.default_rng(seed).uniform(-noise, noise, (H, W)).astype(np.float32)
    img = bg.copy()
    img[ellipse] *= 0.6
    img[far] *= 0.5
    img[subject] = 0.2
    rgb = np.repeat(np.clip(img, 0, 1)[..., None], 3, axis=2)
    alpha = subject.astype(np.float32)
    return rgb, alpha, bg


def test_ratio_finds_subject_shadow():
    rgb, alpha, _ = make_scene()
    shadow, _ = compute_shadow(rgb, alpha, "ratio")
    _, ellipse, _ = _masks()
    assert shadow[ellipse].mean() > 0.3


def test_ratio_clean_elsewhere():
    rgb, alpha, _ = make_scene()
    shadow, _ = compute_shadow(rgb, alpha, "ratio")
    subject, ellipse, far = _masks()
    near_e = cv2.dilate(ellipse.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rest = ~subject & ~near_e & ~far
    assert shadow[rest].mean() < 0.02


def test_ratio_drops_far_shadow():
    rgb, alpha, _ = make_scene()
    shadow, _ = compute_shadow(rgb, alpha, "ratio")
    _, _, far = _masks()
    assert shadow[far].mean() < 0.02


def test_fit_ignores_shadow():
    rgb, alpha, bg = make_scene()
    B, _, _ = fit_background(rgb, alpha)
    _, ellipse, _ = _masks()
    assert np.abs(B[..., 0][ellipse] - bg[ellipse]).max() < 0.05


def test_busy_background_skips():
    rgb, alpha, _ = make_scene(noise=0.3)
    shadow, warnings = compute_shadow(rgb, alpha, "ratio")
    assert shadow is None
    assert any("not plain" in w for w in warnings)


def test_subject_fills_frame_skips():
    rgb, _, _ = make_scene()
    alpha = np.ones((H, W), np.float32)
    alpha[:10, :] = 0  # only 5% background
    shadow, warnings = compute_shadow(rgb, alpha, "ratio")
    assert shadow is None
    assert any("too little background" in w for w in warnings)


def test_large_image_shadow():
    rgb, alpha, _ = make_scene()
    big_rgb = cv2.resize(rgb, (4000, 3000), interpolation=cv2.INTER_NEAREST)
    big_alpha = cv2.resize(alpha, (4000, 3000), interpolation=cv2.INTER_NEAREST)
    shadow, _ = compute_shadow(big_rgb, big_alpha, "ratio")
    assert shadow.shape == (3000, 4000)
    assert shadow.dtype == np.float32


def test_no_halo_at_soft_edges():
    """The photo's subject edge is soft but the mask is tight (as with real models):
    the mixed edge pixels must not become a dark 'shadow' ring around the subject."""
    rgb, alpha, _ = make_scene()
    rgb = cv2.GaussianBlur(rgb, (0, 0), 1.5)  # soft edge in the photo, mask stays sharp
    shadow, _ = compute_shadow(rgb, alpha, "ratio")
    top_ring = shadow[52:60, 110:150]  # just above the subject, far from its shadow E
    assert top_ring.mean() < 0.02


# --- methods B ("model", CLIPSeg) and C ("fdrnet"): a shadow model says where, the ratio says how dark ---

MODEL_METHODS = ("model", "fdrnet")


def _fake_probability(monkeypatch, mask):
    import bgswap.shadows as S

    fake = lambda rgb, device: mask.astype(np.float32)  # noqa: E731
    monkeypatch.setattr(S, "shadow_probability", fake)
    monkeypatch.setattr(S, "fdrnet_probability", fake)


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_model_method_follows_probability(monkeypatch, method):
    rgb, alpha, _ = make_scene()
    subject, ellipse, far = _masks()
    _fake_probability(monkeypatch, ellipse)  # the model only believes E is a shadow
    shadow, _ = compute_shadow(rgb, alpha, method)
    near_e = cv2.dilate(ellipse.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    assert shadow[ellipse].mean() > 0.3
    assert shadow[~subject & ~near_e].mean() < 0.02


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_model_method_ignores_dark_non_shadow(monkeypatch, method):
    """A dark object next to the subject (like spilled powder) is not a shadow if the model says so."""
    rgb, alpha, _ = make_scene()
    _, ellipse, _ = _masks()
    _fake_probability(monkeypatch, np.zeros_like(alpha))  # model sees no shadow at all
    shadow, _ = compute_shadow(rgb, alpha, method)
    assert shadow[ellipse].mean() < 0.02


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_model_method_busy_background_warns_but_runs(monkeypatch, method):
    rgb, alpha, _ = make_scene(noise=0.3)
    _, ellipse, _ = _masks()
    _fake_probability(monkeypatch, ellipse)
    shadow, warnings = compute_shadow(rgb, alpha, method)
    assert shadow[ellipse].mean() > 0.1
    assert any("not plain" in w for w in warnings)


def test_dark_backdrop_skips(monkeypatch):
    """On a black backdrop the ratio is noise: 0 / 0. Skip rather than paint the background black."""
    _fake_probability(monkeypatch, np.ones((H, W)))
    rgb, alpha, _ = make_scene()
    rgb[alpha == 0] = 0.0
    for method in ("ratio", *MODEL_METHODS):
        shadow, warnings = compute_shadow(rgb, alpha, method)
        assert shadow is None
        assert any("too dark" in w for w in warnings)


def test_faint_shadow_fades_without_a_step():
    """A soft shadow edge must fade out in the output too. A hard cut at the noise floor turns the
    fade into a visible step (the speckled edge on the plant box photo)."""
    subject, _, _ = _masks()
    img = np.full((H, W), 0.8, np.float32)
    dark = np.zeros(W, np.float32)
    dark[160:180] = 0.3                       # solid shadow next to the subject...
    dark[180:280] = np.linspace(0.3, 0, 100)  # ...with a long soft edge (0.003 per pixel)
    img[60:140] *= 1 - dark
    img[subject] = 0.2
    rgb = np.repeat(img[..., None], 3, axis=2)
    shadow, _ = compute_shadow(rgb, subject.astype(np.float32), "ratio")
    profile = shadow[80:120, 165:285].mean(axis=0)
    assert profile.max() > 0.25
    assert np.abs(np.diff(profile)).max() < 0.006  # hard cut: 0.011 (a step); the fade itself: 0.003


def test_fdrnet_probability_shape_and_range(monkeypatch):
    """The detector runs at a reduced size; the map comes back at the image's size, in 0..1."""
    import torch

    import bgswap.shadows as S

    monkeypatch.setattr(S, "_fdrnet", lambda device: lambda x: torch.zeros(1, 1, *x.shape[2:]))
    rgb, _, _ = make_scene()
    prob = S.fdrnet_probability(rgb, "cpu")
    assert prob.shape == (H, W)
    assert np.allclose(prob, 0.5)  # sigmoid(0)


def test_unknown_method_raises():
    rgb, alpha, _ = make_scene()
    with pytest.raises(ValueError, match="unknown shadow method"):
        compute_shadow(rgb, alpha, "nope")
