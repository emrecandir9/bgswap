"""Command line: uv run bgswap photo.jpg --color "#1e90ff" [options]"""
import argparse
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .compare import compare
from .core import change_background, load_image, parse_color
from .models import MODELS, get_device


def _colour(s: str) -> str:
    try:
        parse_color(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    return s


def _strength(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number between 0 and 1, got {s!r}")
    if not 0 <= v <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {s}")
    return v


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bgswap", description="Put a person or product on a flat colour background.")
    p.add_argument("inputs", nargs="+", type=Path, help="image file(s)")
    p.add_argument("-c", "--color", required=True, type=_colour, help="background colour, e.g. '#1e90ff' or 'fff'")
    p.add_argument("-m", "--model", default="birefnet", choices=list(MODELS), metavar="MODEL", help=f"segmentation model: {', '.join(MODELS)} (default: birefnet)")
    p.add_argument("--shadows", default="none", choices=["none", "ratio", "model", "fdrnet"], help="keep the subject's shadow (default: none)")
    p.add_argument("--shadow-strength", type=_strength, default=1.0, help="0..1, how much of the shadow to keep (default: 1)")
    p.add_argument("--compare", action="store_true", help="run every model and write one side-by-side grid")
    p.add_argument("--models", help="comma-separated models for --compare (default: all)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="auto, cuda, mps or cpu (default: auto)")
    p.add_argument("-o", "--output", help="output file (one input) or folder; a path without an extension is a folder")
    return p


def _is_folder(output: str) -> bool:
    return output.endswith(("/", "\\")) or Path(output).is_dir() or not Path(output).suffix


def _output_path(src: Path, output: str | None, suffix: str) -> Path:
    name = f"{src.stem}{suffix}.png"
    if output is None:
        return src.with_name(name)
    return Path(output) / name if _is_folder(output) else Path(output)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    names = [n.strip() for n in args.models.split(",")] if args.models else None
    for n in names or []:
        if n not in MODELS:
            parser.error(f"unknown model {n!r} in --models; choose from {', '.join(MODELS)}")
    if args.output and not _is_folder(args.output):
        if len(args.inputs) > 1:
            parser.error("-o must be a folder when there are several inputs")
        suffix = Path(args.output).suffix.lower()
        if Image.registered_extensions().get(suffix) not in Image.SAVE:
            parser.error(f"unknown output extension {suffix!r}; use .png or .jpg")
    try:
        get_device(args.device)
    except ValueError as e:
        parser.error(str(e))
    code = 0
    for src in args.inputs:
        try:
            image, notes = load_image(src)
        except (OSError, UnidentifiedImageError):
            print(f"error: cannot open {src}", file=sys.stderr)
            code = 1
            continue

        for w in notes:
            print(f"warning: {src.name}: {w}", file=sys.stderr)

        if args.compare:
            grid = compare(image, args.color, args.shadows, args.shadow_strength, args.device, names)
            dst = _output_path(src, args.output, "_compare")
            dst.parent.mkdir(parents=True, exist_ok=True)
            grid.save(dst)
            print(f"wrote {dst}")
            continue

        res = change_background(image, args.color, args.model, args.shadows, args.shadow_strength, args.device)
        for w in res.info["warnings"]:
            print(f"warning: {src.name}: {w}", file=sys.stderr)

        dst = _output_path(src, args.output, "_bg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        res.image.save(dst)  # PIL picks PNG or JPEG from the extension
        i = res.info
        print(f"wrote {dst} ({i['model']}, {i['device']}, {i['seconds']}s)")
    return code


if __name__ == "__main__":
    sys.exit(main())
