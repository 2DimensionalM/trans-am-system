"""Regenerate the shared crest and browser icons with CairoSVG and Pillow."""

from io import BytesIO
from pathlib import Path

import cairosvg
from PIL import Image


def main():
    source = Path(__file__).with_name("angel-crest.svg")
    dist = source.resolve().parents[1] / "dist"
    rendered = cairosvg.svg2png(url=str(source), output_width=768, output_height=768)
    with Image.open(BytesIO(rendered)) as master:
        for name, size in (
            ("cb-crest.png", 256),
            ("favicon-32.png", 32),
            ("favicon-192.png", 192),
            ("apple-touch-icon.png", 180),
        ):
            master.resize((size, size), Image.Resampling.LANCZOS).save(
                dist / "assets" / name, optimize=True
            )
        sizes = [(16, 16), (32, 32), (48, 48)]
        frames = [master.resize(size, Image.Resampling.LANCZOS) for size in sizes]
        frames[-1].save(dist / "favicon.ico", sizes=sizes, append_images=frames[:-1])


if __name__ == "__main__":
    main()
