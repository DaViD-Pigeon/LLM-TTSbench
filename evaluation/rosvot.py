"""Blind ROSVOT note transcription and 10 ms comparison with a target score."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from evaluation.acoustics import HOP, STEP
from evaluation.backends import ScorerUnavailable
from evaluation.singing import pitch_accuracy
from utils.annotations import validate_notes

PITCH_METHOD = "rosvot-midi-3c8332b"
# The upstream revision, CPU compatibility patch and published M4Singer checkpoints.
FINGERPRINTS = {
    "inference/rosvot.py": "5ea3a5e0afa476a075eff924c7497770b45941bf2af5f466df558ad5288046cc",
    "checkpoints/rmvpe/model.pt": "19dc1809cf4cdb0a18db93441816bc327e14e5644b72eeaae5220560c6736fe2",
    "checkpoints/rosvot/config.yaml": "2ad2cb756623418c471b7dc2f56175cce88b69a70b4a2c354fa1a78525aa54e2",
    "checkpoints/rosvot/model.pt": "7501fb5f913d971c2f51bcb3063b930027b03206581820a4d2bfdc394c9c3fcb",
    "checkpoints/rwbd/config.yaml": "3bb41f1d9eaa85aa1b3e5b6d94fff4ab4affb39719028ab69b4505974b9a1bc7",
    "checkpoints/rwbd/model.pt": "0bc2d42a6d4b7a05436deb937e2deda1c12de49e5687cfda0bdf6a430120dcd2",
}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def score_notes(target, notes, samples_16k):
    """Sample half-open MIDI intervals on the benchmark clock; rests remain silent."""
    validate_notes(notes, offset=True)
    count = (samples_16k + HOP - 1) // HOP
    times = np.arange(count, dtype=float) * STEP
    hz = np.zeros(count)
    previous_end = 0.0
    for n in notes:
        if n["onset"] < previous_end:
            raise ValueError("Expected time-ordered monophonic ROSVOT notes")
        hz[(times >= n["onset"]) & (times < n["offset"])] = 440 * 2 ** ((n["pitch"] - 69) / 12)
        previous_end = n["offset"]
    return {**pitch_accuracy(target, hz), "method": PITCH_METHOD, "predicted_notes": notes}

class RosvotNotes:
    """Run the pinned author CLI in its own Python import namespace, once per input batch."""
    def __init__(self, root, python=None):
        self.root = Path(root).resolve()
        self.python = os.path.abspath(python or sys.executable)
        for name, expected in FINGERPRINTS.items():
            path = self.root / name
            if not path.is_file() or digest(path) != expected:
                raise ScorerUnavailable(f"Missing or mismatched pinned ROSVOT file: {path}")
        self.by_digest = {}

    def transcribe(self, paths):
        paths = [Path(p).resolve() for p in paths]
        identifiers = [digest(p) for p in paths]
        missing = {h: p for h, p in zip(identifiers, paths) if h not in self.by_digest}
        if missing:
            with tempfile.TemporaryDirectory(prefix="svs-rosvot-") as tmp:
                folder = Path(tmp)
                metadata = folder / "inputs.json"
                metadata.write_text(json.dumps([{"item_name": h, "wav_fn": str(p)} for h,p in missing.items()]))
                # Upstream and the benchmark both define a top-level utils package.
                env = dict(os.environ, PYTHONPATH=str(self.root), CUDA_VISIBLE_DEVICES="",
                           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                           VECLIB_MAXIMUM_THREADS="4", MPLBACKEND="Agg")
                command = [self.python, "-u", "inference/rosvot.py", "--metadata", str(metadata),
                           "-o", str(folder), "--apply_rwbd", "--ds_workers", "0", "--bsz", "1",
                           "--sync_saving", "--no_save_midi", "--no_save_every_npy", "--no_save_final_npy"]
                try:
                    run = subprocess.run(command, cwd=self.root, env=env, text=True,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                except OSError as exc:
                    raise ScorerUnavailable(f"Cannot start ROSVOT: {exc}") from exc
                if run.returncode:
                    raise ScorerUnavailable(f"ROSVOT exited {run.returncode}: {run.stdout[-1800:]}")
                results = {}
                for h in missing:
                    path = folder / "tracks" / (h + ".json")
                    if not path.is_file():
                        raise ScorerUnavailable(f"Missing ROSVOT transcription for audio {h}")
                    notes = json.loads(path.read_text())["notes"]
                    validate_notes(notes, offset=True)
                    results[h] = notes
                self.by_digest.update(results)
        return [self.by_digest[h] for h in identifiers]
