"""Segmentation models.

Each entry in MODELS is a loader: loader(device) -> predict.
predict(PIL image) -> alpha, a float32 HxW array in [0, 1] at the image's size.
To add a model, write a loader and add it to MODELS.
Heavy libraries are imported inside the loaders, so only the chosen model is loaded.
"""
import functools
import os
from typing import Callable

import numpy as np
from PIL import Image

# Let unsupported Apple-GPU ops fall back to CPU instead of crashing. Must be set before torch loads.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

Predictor = Callable[[Image.Image], np.ndarray]


def get_device(name: str = "auto") -> str:
    import torch

    if name in ("cuda", "mps") and not (torch.cuda if name == "cuda" else torch.backends.mps).is_available():
        raise ValueError(f"device {name!r} is not available on this machine")
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resize_alpha(alpha: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a float alpha map to size=(w, h) with bilinear interpolation."""
    a = Image.fromarray(alpha.astype(np.float32), mode="F").resize(size, Image.BILINEAR)
    return np.clip(np.asarray(a, np.float32), 0, 1)


def _birefnet(repo: str, revision: str):
    def load(device: str) -> Predictor:
        import torch
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        model = AutoModelForImageSegmentation.from_pretrained(repo, revision=revision, trust_remote_code=True)
        model.to(device).eval().float()
        prep = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        @torch.no_grad()
        def predict(img: Image.Image) -> np.ndarray:
            x = prep(img.convert("RGB")).unsqueeze(0).to(device)
            pred = model(x)[-1].sigmoid()[0, 0].float().cpu().numpy()
            return _resize_alpha(pred, img.size)

        return predict

    return load


def _ben2(device: str) -> Predictor:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # BEN2 warns about CUDA autocast on import
        from ben2 import BEN_Base
    model = BEN_Base.from_pretrained("PramaLLC/BEN2").to(device).eval()

    def predict(img: Image.Image) -> np.ndarray:
        rgba = model.inference(img.convert("RGB"))  # returns the image with alpha attached
        return _resize_alpha(np.asarray(rgba.getchannel("A"), np.float32) / 255, img.size)

    return predict


def _inspyrenet(device: str) -> Predictor:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Failed to import flet" (its optional GUI)
        from transparent_background import Remover

    remover = Remover(mode="base", device=device)

    def predict(img: Image.Image) -> np.ndarray:
        mask = remover.process(img.convert("RGB"), type="map")  # greyscale saliency map
        return _resize_alpha(np.asarray(mask.convert("L"), np.float32) / 255, img.size)

    return predict


def _isnet(device: str) -> Predictor:
    import rembg  # ONNX Runtime, kept on the CPU whatever --device says

    session = rembg.new_session("isnet-general-use", providers=["CPUExecutionProvider"])

    def predict(img: Image.Image) -> np.ndarray:
        mask = rembg.remove(img.convert("RGB"), session=session, only_mask=True)
        return _resize_alpha(np.asarray(mask, np.float32) / 255, img.size)

    return predict


MODELS: dict[str, Callable[[str], Predictor]] = {
    # trust_remote_code runs the repo's Python code, so pin the revision that was tested.
    "birefnet": _birefnet("ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"),
    "birefnet-matting": _birefnet("ZhengPeng7/BiRefNet-matting", "eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9"),
    "ben2": _ben2,
    "inspyrenet": _inspyrenet,
    "isnet": _isnet,
}


@functools.cache
def get_model(name: str, device: str) -> Predictor:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    return MODELS[name](device)
