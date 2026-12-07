"""Run the pinned official DeEAR Base and fusion once on the archived waveforms."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from evaluation.backends import ScorerUnavailable
from evaluation.metrics import finite

KEYS = ("score_arousal", "score_prosody", "score_nature", "score_expressive")
SOURCE_SHA = "4a091314261e1a71419a191fbb7937e40ba59c3c3e5e7e1c0d9b4e8b26027772"
WEIGHTS = {
    "DeEAR_Base/model.safetensors": "6404ece3edbea457c6f071f1f453bd0b8347dbc87fbe117bdc9cf8d065670210",
    "XGBoost/xgboost_model.json": "f982b04fdaeea48b59e85b7f599cbe20cb560b59433b9a8dc9aec7df855b2aef",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_scores(path, expected):
    scores = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        audio = Path(row["audio_path"])
        if audio not in expected or audio in scores:
            raise ValueError(f"Unexpected DeEAR result path: {audio}")
        scores[audio] = {key: finite(row[key]) for key in KEYS}
    return scores


def predict(audio, paths):
    entry = audio.path("instruct_deear_inference").resolve()
    model = audio.path("instruct_deear_model").resolve()
    checks = {entry: SOURCE_SHA, **{model / name: sha for name, sha in WEIGHTS.items()}}
    for path, expected in checks.items():
        if sha256(path) != expected:
            raise ValueError(f"Unexpected pinned DeEAR asset: {path}")
    interpreter = (
        str(audio.path("instruct_deear_python").absolute())
        if "instruct_deear_python" in audio.config
        else sys.executable
    )
    if any("\n" in str(path) or "\r" in str(path) for path in paths):
        raise ValueError("DeEAR input path contains a newline")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    if "instruct_deear_python" in audio.config:
        env.pop("PYTHONPATH", None)
    if "instruct_deear_cuda" in audio.config:
        env["CUDA_VISIBLE_DEVICES"] = audio.config["instruct_deear_cuda"]
    with tempfile.TemporaryDirectory(prefix="instruct-deear-") as folder:
        source, output = Path(folder) / "audio.txt", Path(folder) / "scores.jsonl"
        source.write_text("".join(f"{path}\n" for path in paths))
        process = subprocess.run(
            [
                interpreter,
                str(entry),
                "--model_dir",
                str(model),
                "--input_path",
                str(source),
                "--output_file",
                str(output),
                "--batch_size",
                "1",
                "--num_workers",
                "0",
            ],
            cwd=entry.parent,
            env=env,
            capture_output=True,
            text=True,
        )
        if process.returncode or not output.is_file():
            raise ScorerUnavailable(
                "DeEAR did not produce scores: " + process.stderr.strip()[-900:]
            )
        return load_scores(output, set(paths))
