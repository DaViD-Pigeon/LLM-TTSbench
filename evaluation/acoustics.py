"""Independent waveform measurements used by the singing, control and instrument operators."""

import json
from collections import defaultdict
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import correlate, stft

from llm_ttsbench.audio import read_at_rate

RATE, HOP = 16000, 160
STEP = HOP / RATE


def boundaries(active):
    edges = np.diff(np.r_[False, active, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def pitch_track(wave):
    """YIN cumulative difference with silence gating, one F0/voicing value per 10 ms."""
    wave = np.asarray(wave, dtype=np.float64)
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError("Expected a finite mono recording")
    size, maxlag, minlag = 960, RATE // 55, RATE // 1200
    padded = np.pad(wave, (size // 2, size // 2))
    track = np.zeros(1 + (len(wave) - 1) // HOP)
    lags = np.arange(1, maxlag + 1)
    for i in range(len(track)):
        frame = padded[i * HOP : i * HOP + size]
        frame = frame - frame.mean()
        if np.sqrt(np.mean(frame * frame)) < 0.001:
            continue
        core = frame[: size - maxlag]
        corr = correlate(frame, core, mode="valid", method="fft")[1:]
        energy = np.r_[0.0, np.cumsum(frame * frame)]
        diff = np.maximum(
            0.0, np.dot(core, core) + energy[lags + len(core)] - energy[lags] - 2 * corr
        )
        cmnd = np.r_[1.0, diff * lags / np.maximum(np.cumsum(diff), 1e-15)]
        candidates = (
            np.flatnonzero(
                (cmnd[minlag:-1] < 0.15)
                & (cmnd[minlag:-1] <= cmnd[minlag - 1 : -2])
                & (cmnd[minlag:-1] <= cmnd[minlag + 1 :])
            )
            + minlag
        )
        if candidates.size:
            lag = int(candidates[0])
            a, b, c = cmnd[lag - 1 : lag + 2]
            denom = a - 2 * b + c
            adjustment = np.clip(0.5 * (a - c) / denom, -0.5, 0.5) if denom > 0 else 0.0
            track[i] = RATE / (lag + adjustment)
    return track


def f0_frame_error(reference, prediction):
    """Voicing disagreements and >20% pitch errors on jointly voiced frames."""
    ref, pred = (np.asarray(x, dtype=float) for x in (reference, prediction))
    if not len(ref) or any(
        x.ndim != 1 or not np.isfinite(x).all() or (x < 0).any() for x in (ref, pred)
    ):
        raise ValueError("Expected 10 ms F0 vectors in Hz (0 = unvoiced)")
    extra = int(np.count_nonzero(pred[len(ref) :]))
    pred = np.pad(pred[: len(ref)], (0, max(0, len(ref) - len(pred))))
    voiced = (ref > 0) & (pred > 0)
    gross = int(np.sum(abs(pred[voiced] - ref[voiced]) > 0.2 * ref[voiced]))
    voicing = int(np.sum((ref > 0) != (pred > 0))) + extra
    return (gross + voicing) / (len(ref) + extra)


def singing_notes(track):
    track = np.asarray(track)
    pitches = np.full(len(track), -1, dtype=int)
    voiced = track > 0
    pitches[voiced] = np.rint(69 + 12 * np.log2(track[voiced] / 440)).astype(int)
    pitches = median_filter(pitches, size=5, mode="nearest")
    notes = []
    for pitch in np.unique(pitches[pitches >= 0]):
        for a, b in boundaries(pitches == pitch):
            if b - a >= 4:
                notes.append({"pitch": int(pitch), "onset": a * STEP, "offset": b * STEP})
    return sorted(notes, key=lambda n: n["onset"])


def envelope(wave):
    padded = np.pad(wave, (0, -len(wave) % HOP))
    rms = np.sqrt(np.mean(padded.reshape(-1, HOP).astype(float) ** 2, axis=1))
    active = np.flatnonzero(rms >= max(0.0001, rms.max() * 0.07))
    if not active.size:
        raise ValueError("No active speech")
    return rms, (active[-1] - active[0] + 1) * STEP


def instrument_magnitude(path, interval=None):
    wave = read_at_rate(path, RATE)
    if interval is not None:
        onset, offset = interval
        if not (0 <= onset < offset <= (len(wave) + 1) / RATE):
            raise ValueError("Instrument template must be within the isolated track")
        wave = wave[round(onset * RATE) : round(offset * RATE)]
    if len(wave) < 640:
        wave = np.pad(wave, (0, 640 - len(wave)))
    _, _, bins = stft(
        wave,
        RATE,
        window="hann",
        nperseg=640,
        noverlap=480,
        nfft=2048,
        boundary="zeros",
        padded=True,
    )
    return abs(bins)


class InstrumentTranscriber:
    """Polyphonic matching pursuit with a fixed, independently recorded note dictionary."""

    def __init__(self, library):
        self.library = Path(library)

    @cached_property
    def dictionary(self):
        groups = defaultdict(list)
        for line in self.library.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            interval = (
                (item["onset"], item["offset"]) if "onset" in item or "offset" in item else None
            )
            mag = instrument_magnitude(self.library.parent / item["audio"], interval)
            energy = np.linalg.norm(mag, axis=0)
            if not energy.max() > 1e-7:
                raise ValueError(f"Silent instrument template: {item['audio']}")
            active = mag[:, energy >= 0.3 * energy.max()]
            vector = active.mean(axis=1)
            groups[(item["instrument"], int(item["pitch"]))].append(vector / np.linalg.norm(vector))
        if not groups:
            raise ValueError("Empty instrument template library")
        keys = sorted(groups)
        matrix = np.column_stack([np.mean(groups[k], axis=0) for k in keys])
        return keys, matrix / np.maximum(np.linalg.norm(matrix, axis=0), 1e-12)

    def __call__(self, path):
        keys, basis = self.dictionary
        mag = instrument_magnitude(path)
        residual = mag.copy()
        activations = np.zeros((len(keys), mag.shape[1]))
        columns = np.arange(mag.shape[1])
        for _ in range(4):
            similarities = basis.T @ residual
            chosen = np.argmax(similarities, axis=0)
            strength = np.maximum(0.0, similarities[chosen, columns])
            activations[chosen, columns] += strength
            residual -= basis[:, chosen] * strength
        threshold = np.maximum(0.16 * activations.max(axis=0), max(1e-6, 0.045 * activations.max()))
        activity = median_filter(activations > threshold, size=(1, 3))
        notes = []
        for (instrument, pitch), mask in zip(keys, activity):
            for a, b in boundaries(mask):
                if b - a >= 4:
                    notes.append(
                        {
                            "instrument": instrument,
                            "pitch": pitch,
                            "onset": a * STEP,
                            "offset": b * STEP,
                        }
                    )
        return sorted(notes, key=lambda n: (n["onset"], n["pitch"], n["instrument"]))
