"""Mask quality scores against a ground-truth alpha. All inputs are HxW float arrays in [0, 1]."""
import cv2
import numpy as np

EDGE_WIDTH = 0.01  # edge band half-width, as a fraction of the image diagonal


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean absolute alpha error over the whole image (the standard DIS and P3M score)."""
    return float(np.abs(pred - gt).mean())


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Overlap of the two masks cut at 0.5. Two empty masks agree perfectly."""
    p, g = pred >= 0.5, gt >= 0.5
    union = (p | g).sum()
    return 1.0 if union == 0 else float((p & g).sum() / union)


def edge_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """Alpha error only near the true outline and on soft pixels (hair, fur, glass), where models differ."""
    r = max(2, round(EDGE_WIDTH * np.hypot(*gt.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    g = (gt >= 0.5).astype(np.uint8)
    band = (cv2.dilate(g, kernel) != cv2.erode(g, kernel)) | ((gt > 0.01) & (gt < 0.99))
    return float(np.abs(pred - gt)[band].mean()) if band.any() else 0.0
