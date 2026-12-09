"""Generate the frozen dataset's CSV/PNG assets and portable manifest references.

The signal-processing implementation is shared with the original pilot encoder.
Existing case fields and WAVs are preserved. Run with --verify-only to audit a copy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from render_pilot_spectrograms import atomic_write, read_cases, render_case


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def refresh_checksums(root: Path) -> None:
    lines = [f"{digest(path)}  {path.relative_to(root).as_posix()}\n"
             for path in sorted(root.rglob("*"))
             if path.is_file() and path.name != "SHA256SUMS" and not path.name.startswith(".")]
    atomic_write(root / "SHA256SUMS", "".join(lines).encode())


def prepare(root: Path) -> None:
    cases = read_cases(root / "cases.jsonl")
    bundled = read_cases(root / "bundled_cases.jsonl")
    if {c["case_id"] for c in cases} != {c["case_id"] for c in bundled}:
        raise ValueError("case inventories differ")
    out = root / "spectrograms"
    for name in ("text", "png"):
        (out / name).mkdir(parents=True, exist_ok=True)
    artifacts, fields = [], {}
    for number, case in enumerate(cases, 1):
        artifact = render_case(case, out, root)
        for name in ("text_path", "png_path"):
            artifact[name] = Path(artifact[name]).relative_to(root).as_posix()
        artifacts.append(artifact)
        metadata = {k: v for k, v in artifact.items() if k not in ("case_id", "text_path", "png_path")}
        metadata.update(png_encoding="8bit_grayscale_db", png_frequency_direction="bottom_to_top")
        fields[case["case_id"]] = dict(csv_path=artifact["text_path"], png_path=artifact["png_path"],
                                       spectrogram=metadata)
        if number % 50 == 0 or number == len(cases):
            print(f"Encoded {number}/{len(cases)}", flush=True)
    for name, rows in (("cases.jsonl", cases), ("bundled_cases.jsonl", bundled)):
        atomic_write(root / name, jsonl([{**row, **fields[row['case_id']]} for row in rows]))
    atomic_write(root / "spectrograms.jsonl", jsonl(artifacts))
    index = root / "index.csv"
    if index.exists():
        with index.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            names = list(reader.fieldnames)
            rows = list(reader)
        for name in ("csv_path", "png_path"):
            if name not in names:
                names.append(name)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{k: fields[row['case_id']][k] for k in ('csv_path', 'png_path')}})
        atomic_write(index, buffer.getvalue().encode("utf-8"))
    info_path = root / "dataset_info.json"
    info = json.loads(info_path.read_text())
    info.update(case_manifest_sha256=digest(root / "cases.jsonl"),
                bundled_manifest_sha256=digest(root / "bundled_cases.jsonl"))
    info["spectrogram_assets"] = {
        "representation_version": "pilot_stft_csv_v2", "case_count": len(cases),
        "csv_count": len(cases), "png_count": len(cases),
        "path_base": "directory containing cases.jsonl",
        "artifact_manifest": "spectrograms.jsonl",
        "artifact_manifest_sha256": digest(root / "spectrograms.jsonl"),
        "csv": {"frequency_rows": 64, "frequency_step_hz": 125, "time_step_s": 0.04,
                "db_range": [-80, 0], "db_step": 1, "header": False},
        "png": {"frequency_rows": 513, "frequency_step_hz": 15.625, "time_step_s": 0.004,
                "mode": "L", "db_range": [-80, 0], "pooled": False},
    }
    atomic_write(info_path, (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode())
    refresh_checksums(root)


def verify(root: Path) -> dict:
    cases = read_cases(root / "cases.jsonl")
    for case in cases:
        metadata = case["spectrogram"]
        for path_key, hash_key in (("csv_path", "text_sha256"), ("png_path", "png_sha256"),
                                   ("audio_path", "audio_sha256")):
            if digest(root / case[path_key]) != metadata[hash_key]:
                raise ValueError(f"{case['case_id']}: {path_key} checksum mismatch")
        matrix = np.loadtxt(root / case["csv_path"], delimiter=",")
        if (matrix.shape != (64, metadata["text_columns"]) or
                not np.all((matrix >= -80) & (matrix <= 0) & (matrix == np.rint(matrix)))):
            raise ValueError(f"{case['case_id']}: invalid CSV")
        with Image.open(root / case["png_path"]) as image:
            image.load()
            if image.mode != "L" or image.size != (metadata["png_width"], 513):
                raise ValueError(f"{case['case_id']}: invalid PNG")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if digest(root / relative) != expected:
            raise ValueError(f"{relative}: release checksum mismatch")
    return {"verified_pairs": len(cases), "counts_by_task": dict(Counter(c["task"] for c in cases)),
            "csv_bytes": sum((root / c["csv_path"]).stat().st_size for c in cases),
            "png_bytes": sum((root / c["png_path"]).stat().st_size for c in cases)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[1] / "dataset")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    if not args.verify_only:
        prepare(root)
    print(json.dumps(verify(root), indent=2))


if __name__ == "__main__":
    main()
