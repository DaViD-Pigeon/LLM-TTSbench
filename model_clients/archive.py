"""Publish an already rendered candidate into the same archive as model_clients run."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import soundfile as sf

from llm_ttsbench.chat import save
from utils.manifest import input_signature, load_manifest
from utils.run_archive import RunArchive, component, sha256


def archive_render(archive, case, code, wav):
    """Register source and WAV together. An identical retry returns the existing folder."""
    code, wav = Path(code), Path(wav)
    if not code.is_file() or not code.stat().st_size or not code.suffix:
        raise ValueError("Expected a nonempty source file with its file extension")
    source_name = component("drawing.py" if code.suffix.lower() == ".py" else "source" + code.suffix.lower())
    folder = archive.folder(case)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".import-") as tmp:
        stage = Path(tmp)
        shutil.copyfile(code, stage / source_name)
        shutil.copyfile(wav, stage / "audio.wav")
        info = sf.info(stage / "audio.wav")
        if info.format not in {"WAV", "WAVEX", "RF64"} or not info.frames:
            raise ValueError("Expected a nonempty WAV file")
        render = {"audio_sha256": sha256(stage / "audio.wav"), "renderer": archive.renderer,
                  "sample_rate": info.samplerate, "channels": info.channels, "frames": info.frames}
        meta = {**archive.identity(case), "task": case["task"], "id": case["id"], "status": "ok",
                "input_sha256": input_signature(case), "source_file": source_name,
                "source_sha256": sha256(stage / source_name), "origin": "imported"}
        folder.mkdir(exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = folder / "response.json"
            files = {source_name: meta["source_sha256"], "audio.wav": render["audio_sha256"]}
            if receipt.exists():
                if (json.loads(receipt.read_text()) != meta or
                        json.loads((folder / "render.json").read_text()) != render or
                        any(sha256(folder / name) != digest for name, digest in files.items())):
                    raise ValueError(f"A different candidate is already archived at {folder}")
                return folder
            if (folder / "request.json").exists():
                raise ValueError(f"A model request already owns {folder}")
            # Also permits registering files already copied into the destination.
            for name, digest in files.items():
                if (folder / name).exists() and sha256(folder / name) != digest:
                    raise ValueError(f"Conflicting artifact at {folder / name}")
            for name in files:
                (stage / name).replace(folder / name)
            save(folder / "render.json", render)
            save(receipt, meta)
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--renderer", required=True)
    p.add_argument("--case-id", required=True)
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    args = p.parse_args()
    cases = load_manifest(args.manifest, selected_case=args.case_id)
    if len(cases) != 1:
        p.error("--case-id must identify one case in the given manifest")
    archive = RunArchive(args.runs_root, args.model, args.renderer)
    print(archive_render(archive, cases[0], args.code, args.audio))


if __name__ == "__main__":
    main()
