"""Prepare and export interchangeable, label-free representations of one recording."""

import argparse
import json
from pathlib import Path

from .spectrogram import Spectrum, png_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("output_dir", type=Path)
    args = p.parse_args()
    spectrum = Spectrum.from_audio(args.audio)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "spectrum.py").write_text(spectrum.python_text(), encoding="utf-8")
    (dest / "spectrum.png").write_bytes(png_bytes(spectrum.pixels()))
    (dest / "matched.png").write_bytes(png_bytes(spectrum.pixels(matched=True)))
    _, peak = spectrum.quantized()
    (dest / "input.json").write_text(
        json.dumps(
            {
                "spectrum_text": "spectrum.py",
                "spectrum_png": "spectrum.png",
                "matched_png": "matched.png",
                "peak_amplitude": peak,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
