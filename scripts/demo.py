"""A one-page web demo: upload a photo, pick a colour, model and shadow method.

    uv run --group demo python scripts/demo.py     # then open http://127.0.0.1:7860
"""
import re
from pathlib import Path

import gradio as gr

from bgswap import change_background
from bgswap.compare import compare
from bgswap.models import MODELS

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def _hex(color: str) -> str:
    """Gradio's colour picker may return 'rgba(r, g, b, a)' instead of '#rrggbb'."""
    if color.startswith("rgb"):
        r, g, b = (round(float(v)) for v in re.findall(r"[\d.]+", color)[:3])
        return f"#{r:02x}{g:02x}{b:02x}"
    return color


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
        gr.Radio(["none", "ratio", "model"], value="none", label="shadows (ratio = method A, model = method B)"),
        gr.Slider(0, 1, value=1, step=0.05, label="shadow strength"),
        gr.Checkbox(label="compare all models (slow)"),
    ],
    outputs=[gr.Image(type="pil", format="png", label="result"), gr.Textbox(label="info")],
    examples=[[str(SAMPLES / f), "#1e90ff", "birefnet", s, 1, False]
              for f, s in [("shadow_bag_yellow.jpg", "ratio"), ("shadow_soft_jar_marble.jpg", "model"),
                           ("hair_flyaway.jpg", "none"), ("glass_stripe_shadows.jpg", "none")]],
    title="bgswap",
    description="Put a person or product on a flat colour background, optionally keeping its shadow.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
