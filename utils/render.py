"""Execute an audited draw() out of process and reuse the original fixed-gain Griffin–Lim."""

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from llm_ttsbench import draw as restricted
from llm_ttsbench.audio import GAIN, render_spectrum
from llm_ttsbench.audio import griffin_lim as invert_magnitude
from llm_ttsbench.chat import model_text
from llm_ttsbench.config import SPECTROBENCH, SPECTRUM_GRIDS


class InvalidDrawing(ValueError):
    """The model's program violates the output contract."""


def griffin_lim(db):
    """Convert the benchmark dB matrix to its fixed-gain mono 16 kHz waveform."""
    grid = SPECTRUM_GRIDS[SPECTROBENCH]
    db = np.asarray(db, dtype=np.float32)
    if (
        db.ndim != 2
        or db.shape[0] != grid.bins
        or db.shape[1] < 2
        or not np.isfinite(db).all()
        or db.min() < grid.db_floor
        or db.max() > 0
    ):
        raise ValueError("Expected a finite 513-row spectrogram in [-80, 0] dB")
    magnitude = 10.0 ** (db / 20.0)
    wave = invert_magnitude(magnitude, profile=SPECTROBENCH) * (GAIN * grid.magnitude_reference)
    return np.clip(wave, -0.999, 0.999)


def render_program(answer, folder, limits, *, speech=False, timeout=25):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source = model_text(answer)
    fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)```", source, re.DOTALL)
    source = fence[1] if fence else source
    drawing = folder / "drawing.py"
    drawing.write_text(source.rstrip() + "\n", encoding="utf-8")
    try:
        tree = ast.parse(source)
        entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "draw"]
        if len(entries) != 1:
            raise InvalidDrawing("Expected one top-level draw()")
        args = entries[0].args
        if args.posonlyargs or args.args or args.kwonlyargs or args.vararg or args.kwarg:
            raise InvalidDrawing("draw() must take no parameters")
        if any(
            isinstance(n, ast.Attribute) and n.attr in {"random", "default_rng"}
            for n in ast.walk(tree)
        ):
            raise InvalidDrawing("Random generators are outside this protocol")
    except SyntaxError as exc:
        raise InvalidDrawing(str(exc)) from exc
    grid = SPECTRUM_GRIDS[SPECTROBENCH]
    low, high = limits
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "grid.npy"
        command = [
            sys.executable,
            "-I",
            restricted.__file__,
            str(drawing.resolve()),
            str(target),
            "--bins",
            str(grid.bins),
            "--min-frames",
            str(low),
            "--max-frames",
            str(high),
            "--db-floor",
            str(grid.db_floor),
        ]
        try:
            run = subprocess.run(
                command,
                check=False,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={"PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1"},
            )
        except subprocess.TimeoutExpired as exc:
            raise InvalidDrawing("draw() exceeded the time limit") from exc
        if run.returncode:
            lines = run.stderr.strip().splitlines()
            raise InvalidDrawing(lines[-1] if lines else f"draw() exited {run.returncode}")
        db = np.load(target, allow_pickle=False)
    magnitude = 10.0 ** (db / 20.0)
    np.save(folder / "magnitude.npy", magnitude, allow_pickle=False)
    return render_spectrum(folder, magnitude, speech, profile=SPECTROBENCH, frame_range=limits)
