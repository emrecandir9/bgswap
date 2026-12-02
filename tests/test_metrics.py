import numpy as np
import pytest

from bgswap.metrics import edge_mae, iou, mae


def _square(h=100, w=100, top=30, size=40):
    a = np.zeros((h, w), np.float32)
    a[top : top + size, top : top + size] = 1.0
    return a


def test_mae_perfect_and_inverted():
    gt = _square()
    assert mae(gt, gt) == 0.0
    assert mae(1 - gt, gt) == pytest.approx(1.0)


def test_iou_perfect_disjoint_and_half():
    gt = _square()
    assert iou(gt, gt) == 1.0
    assert iou(_square(top=0, size=20), _square(top=50, size=20)) == 0.0
    half = gt.copy()
    half[30:50, 30:70] = 0  # predict only the lower half of the square
    assert iou(half, gt) == pytest.approx(0.5)


def test_iou_both_empty_is_perfect():
    empty = np.zeros((10, 10), np.float32)
    assert iou(empty, empty) == 1.0


def test_edge_mae_ignores_errors_far_from_the_edge():
    gt = _square()
    pred = gt.copy()
    pred[0:5, 90:100] = 1.0  # a wrong speck in the far corner
    assert mae(pred, gt) > 0
    assert edge_mae(pred, gt) == 0.0


def test_edge_mae_sees_a_shrunken_outline():
    gt = _square()
    pred = _square(top=33, size=34)  # 3 px eaten off every side
    assert edge_mae(pred, gt) > 0.1


def test_edge_band_includes_soft_pixels():
    """Hair in a matte is soft (0 < alpha < 1) and may be far from the 0.5 outline: it must still count."""
    gt = _square()
    gt[5:10, 5:10] = 0.3  # a wisp of soft alpha far from the square
    pred = _square()  # misses the wisp
    assert edge_mae(pred, gt) > 0
