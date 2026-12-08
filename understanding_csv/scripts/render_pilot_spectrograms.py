"""Encode PCM WAVs as numeric spectrograms for audio-understanding requests.

Usage:
  python scripts/render_pilot_spectrograms.py --cases cases.jsonl --out artifacts

Relative audio_path values are resolved from the project root.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE_HZ = 16_000
N_FFT = 1024
HOP_SAMPLES = 64
FREQUENCY_GROUP_BINS = 8
TIME_GROUP_FRAMES = 10
DB_FLOOR = -80
DB_CEILING = 0
REPRESENTATION_VERSION = "pilot_stft_csv_v2"


def read_audio(case: dict, audio_root: Path = ROOT) -> tuple[np.ndarray, str]:
    audio_path = audio_root / case["audio_path"]
    contents = audio_path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if "audio_sha256" in case and case["audio_sha256"] != digest:
        raise ValueError(f"{audio_path}: WAV SHA-256 differs from the case manifest")
    with wave.open(io.BytesIO(contents), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE_HZ):
            raise ValueError(f"{audio_path}: expected 16 kHz mono PCM16 WAV")
        sample_count = wav.getnframes()
        pcm = wav.readframes(sample_count)
        if not sample_count or len(pcm) != sample_count * 2:
            raise ValueError(f"{audio_path}: WAV is empty or truncated")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0, digest


def stft_power(samples: np.ndarray) -> np.ndarray:
    """Return relative one-sided power, with frequency first and time second."""
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)
    scale = np.full(N_FFT // 2 + 1, 2.0 / window.sum())
    scale[[0, -1]] /= 2.0

    # Zero padding centers the first window at sample 0. Only keep windows
    # whose centers coincide with an original sample.
    padded = np.pad(samples, N_FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_SAMPLES]
    frame_count = (len(samples) + HOP_SAMPLES - 1) // HOP_SAMPLES
    power = np.empty((len(scale), frame_count))
    for first in range(0, frame_count, 512):
        last = min(first + 512, frame_count)
        spectrum = np.fft.rfft(frames[first:last] * window, axis=1)
        power[:, first:last] = np.square(np.abs(spectrum) * scale).T
    return power


def pool_power(power: np.ndarray) -> np.ndarray:
    # The final band spans bins 504 through 512, including Nyquist.
    bands = np.arange(0, power.shape[0] - 1, FREQUENCY_GROUP_BINS)
    blocks = np.arange(0, power.shape[1], TIME_GROUP_FRAMES)
    band_counts = np.diff(np.append(bands, power.shape[0]))
    block_counts = np.diff(np.append(blocks, power.shape[1]))
    band_power = np.add.reduceat(power, bands, axis=0)
    block_power = np.add.reduceat(band_power, blocks, axis=1)
    return block_power / (band_counts[:, None] * block_counts[None, :])


def to_db(power: np.ndarray) -> np.ndarray:
    floor_power = 10.0 ** (DB_FLOOR / 10.0)
    return (10.0 * np.log10(np.maximum(power, floor_power))).clip(DB_FLOOR, DB_CEILING)


def encode_text_matrix(power: np.ndarray) -> bytes:
    """Serialize pooled power as a headerless CSV matrix of integer dB levels."""
    values = np.rint(to_db(power)).astype(np.int8).tolist()
    return ("\n".join(",".join(map(str, row)) for row in values) + "\n").encode("ascii")


def grayscale_png(power: np.ndarray) -> bytes:
    levels = (to_db(power[::-1]) - DB_FLOOR) * (255.0 / (DB_CEILING - DB_FLOOR))
    pixels = np.rint(levels).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    return out.getvalue()


def atomic_write(path: Path, contents: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            handle.write(contents)
            handle.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def render_case(case: dict, out: Path, audio_root: Path = ROOT) -> dict:
    case_id = case["case_id"]
    samples, audio_digest = read_audio(case, audio_root)
    power = stft_power(samples)
    pooled = pool_power(power)
    text = encode_text_matrix(pooled)
    png = grayscale_png(power)
    text_digest = hashlib.sha256(text).hexdigest()
    png_digest = hashlib.sha256(png).hexdigest()
    # Keep paths tied to content so a failed rerun leaves the previous manifest usable.
    text_path = out / "text" / f"{case_id}-{text_digest[:16]}.csv"
    png_path = out / "png" / f"{case_id}-{png_digest[:16]}.png"
    atomic_write(text_path, text)
    atomic_write(png_path, png)

    return {
        "case_id": case_id,
        "representation_version": REPRESENTATION_VERSION,
        "audio_sha256": audio_digest,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "n_fft": N_FFT,
        "hop_samples": HOP_SAMPLES,
        "duration_s": len(samples) / SAMPLE_RATE_HZ,
        "db_reference": "full_scale_sine_coherent_gain",
        "db_floor": DB_FLOOR,
        "db_ceiling": DB_CEILING,
        "quantization_bins": DB_CEILING - DB_FLOOR + 1,
        "frequency_bin_hz": FREQUENCY_GROUP_BINS * SAMPLE_RATE_HZ / N_FFT,
        "frame_step_s": TIME_GROUP_FRAMES * HOP_SAMPLES / SAMPLE_RATE_HZ,
        "text_rows": pooled.shape[0],
        "text_columns": pooled.shape[1],
        "text_encoding": "csv_integer_db",
        "text_path": str(text_path),
        "text_sha256": text_digest,
        "png_frequency_bin_hz": SAMPLE_RATE_HZ / N_FFT,
        "png_frame_step_s": HOP_SAMPLES / SAMPLE_RATE_HZ,
        "png_height": power.shape[0],
        "png_width": power.shape[1],
        "png_path": str(png_path),
        "png_sha256": png_digest,
    }


def read_cases(path: Path) -> list[dict]:
    cases = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            case = json.loads(line)
            case_id = case.get("case_id") if isinstance(case, dict) else None
            if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", case_id):
                raise ValueError(f"{path}:{line_number}: invalid case_id")
            if not isinstance(case.get("audio_path"), str) or not case["audio_path"]:
                raise ValueError(f"{path}:{line_number}: missing audio_path")
            if case_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate case_id {case_id}")
            cases.append(case)
            seen.add(case_id)
    if not cases:
        raise ValueError(f"{path}: empty case manifest")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, default=ROOT,
                        help="Directory relative to which case audio paths are resolved.")
    args = parser.parse_args()

    cases = read_cases(args.cases)
    out = args.out.resolve()
    (out / "text").mkdir(parents=True, exist_ok=True)
    (out / "png").mkdir(exist_ok=True)
    rows = [render_case(case, out, args.audio_root) for case in cases]
    manifest = out / "artifacts.jsonl"
    atomic_write(manifest, "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))
    print(f"Wrote {len(rows)} spectrogram pairs to {manifest}")


if __name__ == "__main__":
    main()
