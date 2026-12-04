"""Canonical magnitude, pooled Python text, and original or matched grayscale PNGs."""

import ast
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from llm_ttsbench.audio import code_string, encode_magnitude, read_at_rate
from llm_ttsbench.config import SPECTROBENCH, SPECTRUM_GRIDS

GRID = SPECTRUM_GRIDS[SPECTROBENCH]


@dataclass
class Spectrum:
    magnitude: np.ndarray  # unnormalized STFT, frequency by time

    @classmethod
    def from_audio(cls, path):
        wave = read_at_rate(path, GRID.rate)
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError("Empty or non-finite recording")
        stft = torch.stft(
            torch.as_tensor(wave, dtype=torch.float32),
            GRID.fft,
            GRID.hop,
            win_length=GRID.window,
            window=torch.hann_window(GRID.window),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        return cls(stft.abs().numpy())

    def db(self):
        return np.clip(
            20 * np.log10(np.maximum(self.magnitude / GRID.magnitude_reference, 1e-12)),
            GRID.db_floor,
            0,
        )

    def quantized(self):
        # Every cell pools four frequency bins and four hops; Nyquist is the extra endpoint.
        mag = self.magnitude[:-1]
        mag = np.pad(mag, ((0, 0), (0, -mag.shape[1] % 4)), mode="edge")
        pooled = np.sqrt(np.mean(mag.reshape(128, 4, -1, 4) ** 2, axis=(1, 3)))
        if pooled.max() <= 1e-8:
            return np.zeros(pooled.T.shape, dtype=np.uint8), 0.0
        return encode_magnitude(pooled)

    def python_text(self):
        levels, peak = self.quantized()
        return code_string(levels, peak)

    def pixels(self, matched=False):
        if matched:
            levels, _ = self.quantized()
            scaled = levels.T.astype(np.float32) / 9
        else:
            scaled = (self.db() - GRID.db_floor) / -GRID.db_floor
        return np.rint(scaled[::-1] * 255).astype(np.uint8)


def png_bytes(pixels):
    output = BytesIO()
    Image.fromarray(pixels).save(output, format="PNG")
    return output.getvalue()


def import_quantized(path):
    """Read only canonical grid literals, then serialize them again without executing source."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))

    def literals(nodes, keys):
        values = {}
        for node in nodes:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in keys:
                    if target.id in values:
                        raise ValueError(f"Duplicate spectrum field {target.id}")
                    values[target.id] = ast.literal_eval(node.value)
        if set(values) != set(keys):
            raise ValueError("Missing quantized spectrum fields")
        return values

    fields = literals(
        tree.body, ("frame_hop_ms", "frequency_cell_hz", "relative_db_step", "peak_amplitude")
    )
    if (fields["frame_hop_ms"], fields["frequency_cell_hz"], fields["relative_db_step"]) != (
        16,
        62.5,
        7,
    ):
        raise ValueError("Expected the 128-cell, 16 ms, 7 dB text profile")
    peak = float(fields["peak_amplitude"])
    entries = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "draw"
    ]
    if len(entries) != 1 or not np.isfinite(peak) or peak < 0:
        raise ValueError("Invalid quantized spectrum header")
    frames = literals(entries[0].body, ("frames",))["frames"]
    if (
        not isinstance(frames, (tuple, list))
        or not frames
        or not all(
            isinstance(row, str) and len(row) == 128 and row.isascii() and row.isdigit()
            for row in frames
        )
    ):
        raise ValueError("Expected 128 ASCII digits in each quantized frame")
    return np.array([list(row) for row in frames], dtype=np.uint8), peak


def representation(fields, base, mode):
    """Return a neutral description plus Python text or time-ordered PNG bytes."""
    base = Path(base)
    hop, bins = (4, 513) if mode == "png" else (16, 128)
    if mode == "text":
        description = (
            "Read the Python source as text. Each digit string is one 16 ms frame. "
            "Its 128 entries are 62.5 Hz cells, low to high. Levels step by 7 dB."
        )
        if fields.get("spectrum_text"):
            code = code_string(*import_quantized(base / fields["spectrum_text"]))
        else:
            code = Spectrum.from_audio(base / fields["audio"]).python_text()
        return description + "\n\n```python\n" + code.rstrip() + "\n```", []
    if mode not in {"png", "matched_png"}:
        raise ValueError(f"Unknown spectrum input mode {mode}")
    image_key = "spectrum_png" if mode == "png" else "matched_png"
    peak = None
    if fields.get(image_key):
        with Image.open(base / fields[image_key]) as img:
            pixels = np.asarray(img.convert("L"))
        peak = fields.get("peak_amplitude")
        if mode == "matched_png" and peak is None:
            raise ValueError("An imported matched_png needs the quantizer peak_amplitude")
        if mode == "matched_png" and (
            not np.isfinite(float(peak))
            or float(peak) < 0
            or not np.isin(pixels, np.rint(np.arange(10) * 255 / 9)).all()
        ):
            raise ValueError(
                "Expected the ten canonical grayscale levels and a finite nonnegative peak"
            )
    else:
        spectrum = Spectrum.from_audio(base / fields["audio"])
        pixels = spectrum.pixels(mode == "matched_png")
        if mode == "matched_png":
            _, peak = spectrum.quantized()
    if pixels.shape[0] != bins:
        raise ValueError(f"Expected an unscaled {bins}-row spectrogram PNG")
    scale = (
        "Fixed brightness from -80 to 0 dB relative to STFT magnitude 100."
        if mode == "png"
        else f"Ten brightness levels, 7 dB per level, peak STFT magnitude {float(peak):.9g}."
    )
    width = 1024
    images = [
        (i * hop / 1000, png_bytes(pixels[:, i : i + width]))
        for i in range(0, pixels.shape[1], width)
    ]
    description = (
        f"Read the grayscale magnitude spectrogram. Time increases left to right "
        f"({hop} ms per column); frequency increases bottom to top "
        f"({bins} rows, {15.625 if mode == 'png' else 62.5} Hz spacing). "
        f"{scale} Consecutive image tiles share the clip's time coordinates."
    )
    return description, images
