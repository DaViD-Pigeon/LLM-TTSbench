"""Build language-specific DNSMOS/SQUIM anchors from disjoint real speech recordings."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch

from evaluation.backends import AudioScorers
from evaluation.metrics import LANGUAGES, language, mean
from llm_ttsbench.chat import save
from llm_ttsbench.config import SPECTROBENCH
from utils.render import griffin_lim
from utils.spectrogram import GRID, Spectrum


def add_pink_noise(wave, rng):
    freq = np.fft.rfftfreq(len(wave), 1 / GRID.rate)
    spectrum = np.fft.rfft(rng.normal(size=len(wave)))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(freq[1:])
    noise = np.fft.irfft(spectrum, n=len(wave))
    noise *= np.linalg.norm(wave) * 10 ** (0.5) / np.linalg.norm(noise)
    mixture = wave + noise
    return mixture / max(1.0, float(np.max(abs(mixture))) / 0.999)


def calibrate(manifest, backend, seed):
    grouped = defaultdict(list)
    provenance = []
    seen = set()
    with TemporaryDirectory() as temp:
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            path = manifest.parent / row["audio"]
            lang = language(row["language"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate calibration recording: {path}")
            seen.add(digest)
            rng = np.random.default_rng(int(digest[:16], 16) ^ seed)
            grid = Spectrum.from_audio(path)
            if grid.db().max() <= GRID.db_floor:
                raise ValueError(f"Silent calibration recording: {path}")
            clean = griffin_lim(grid.db())
            for label, wave in (("high", clean), ("low", add_pink_noise(clean, rng))):
                target = Path(temp) / f"{label}.wav"
                sf.write(target, wave, GRID.rate, subtype="PCM_16")
                for metric, value in backend.quality(target).items():
                    grouped[(lang, metric, label)].append(value)
            provenance.append({"language": lang, "source": row["audio"], "sha256": digest})
    anchors = {}
    for lang in LANGUAGES:
        anchors[lang] = {}
        for metric in ("dnsmos_ovrl", "squim_pesq"):
            bounds = {k: mean(grouped[(lang, metric, k)]) for k in ("low", "high")}
            if bounds["low"] >= bounds["high"]:
                raise ValueError(
                    f"{lang}/{metric}: full-quality anchor must exceed degraded anchor"
                )
            anchors[lang][metric] = bounds
    return {
        "anchors": anchors,
        "seed": seed,
        "snr_db": -10,
        "sources": provenance,
        "profile": SPECTROBENCH,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, calibrate(a.manifest, AudioScorers(), a.seed))


if __name__ == "__main__":
    main()
