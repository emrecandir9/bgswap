"""A one-page web demo: upload a photo, pick a colour, model and shadow method.

    uv run --group demo python scripts/demo.py     # then open http://127.0.0.1:7860

The same file runs the Hugging Face Space (see space/README.md), where it is app.py and runs on
ZeroGPU: a shared GPU that is attached only while a function decorated with @GPU runs.
"""
import os
import re
from pathlib import Path

import gradio as gr

from bgswap import change_background
from bgswap.compare import compare
from bgswap.models import MODELS, get_model
from bgswap.shadows import _clipseg, _fdrnet

ON_SPACE = bool(os.environ.get("SPACE_ID"))
if ON_SPACE:
    import spaces

    GPU = spaces.GPU
    # Load every model at startup. A download inside a @GPU call would use up the visitor's GPU time.
    for name in MODELS:
        get_model(name, "cuda")
    _clipseg("cuda")
    _fdrnet("cuda")
else:
    def GPU(**_):  # no-op off the Space
        return lambda fn: fn

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples" if (HERE / "samples").is_dir() else HERE.parent / "samples"  # Space: next to app.py


def _hex(color: str) -> str:
    """Gradio's colour picker may return 'rgba(r, g, b, a)' instead of '#rrggbb'."""
    if color.startswith("rgb"):
        r, g, b = (round(float(v)) for v in re.findall(r"[\d.]+", color)[:3])
        return f"#{r:02x}{g:02x}{b:02x}"
    return color


def _gpu_seconds(image, color, model, shadows, strength, all_models):
    """GPU time to reserve per call (models are already loaded). ZeroGPU refuses a call when the
    reservation is more than the visitor's remaining daily time, so keep it small."""
    return 40 if all_models else 20


@GPU(duration=_gpu_seconds)
def run(image, color, model, shadows, strength, all_models):
    if image is None:
        raise gr.Error("Upload an image first.")
    if all_models:
        return compare(image, _hex(color), shadows, strength), "all models, see the labels for times"
    res = change_background(image, _hex(color), model, shadows, strength)
    i = res.info
    note = f"{i['model']} on {i['device']}, {i['seconds']} s"
    return res.image, note + "".join(f"\nwarning: {w}" for w in i["warnings"])


demo = gr.Interface(
    fn=run,
    inputs=[
        gr.Image(type="pil", label="photo"),
        gr.ColorPicker(value="#1e90ff", label="background colour"),
        gr.Dropdown(list(MODELS), value="birefnet", label="model"),
        gr.Radio(["none", "ratio", "model", "fdrnet"], value="none",
                 label="shadows (ratio = method A, model = method B, fdrnet = method C)"),
        gr.Slider(0, 1, value=1, step=0.05, label="shadow strength"),
        gr.Checkbox(label="compare all models (slow)"),
    ],
    outputs=[gr.Image(type="pil", format="png", label="result"), gr.Textbox(label="info")],
    examples=[[str(SAMPLES / f), c, "birefnet", s, 1, False]
              for f, c, s in [("shadow_model_fullbody.jpg", "#d98383", "model"),
                              ("white_on_white_shirt.jpg", "#a68fd0", "ratio"),
                              ("glass_colour_shadows.jpg", "#7fa8d6", "ratio"),
                              ("shadow_bag_yellow.jpg", "#1e90ff", "ratio"),
                              ("shadow_soft_jar_marble.jpg", "#1e90ff", "model"),
                              ("hair_flyaway.jpg", "#1e90ff", "none"),
                              ("glass_stripe_shadows.jpg", "#1e90ff", "none")]],
    title="bgswap",
    description="Put a person or product on a flat colour background, optionally keeping its shadow.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
