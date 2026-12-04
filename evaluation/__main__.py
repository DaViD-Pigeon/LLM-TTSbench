import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from llm_ttsbench.chat import save
from prompts import TASKS
from utils.manifest import load_manifest

from .backends import AudioScorers
from .runner import evaluate


def main():
    p = argparse.ArgumentParser(
        description="Score one archived benchmark run on the frozen manifest"
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Scoring model paths and calibration file")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, action="append")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text()) if args.config else {}
    audio = AudioScorers(cfg, base=args.config.parent if args.config else ".")
    report = evaluate(
        load_manifest(args.manifest, args.task), args.manifest.parent, args.run_dir, audio
    )
    report["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    report["scorer_config_sha256"] = (
        hashlib.sha256(args.config.read_bytes()).hexdigest() if args.config else None
    )
    report["packages"] = {}
    for name in (
        "numpy",
        "scipy",
        "torch",
        "torchaudio",
        "transformers",
        "torchmetrics",
        "onnxruntime",
        "librosa",
        "pyloudnorm",
        "audiobox-aesthetics",
        "soundfile",
        "Pillow",
    ):
        try:
            report["packages"][name] = version(name)
        except PackageNotFoundError:
            continue
    report["scoring_inputs"] = {}
    for name in ("calibration", "instrument_library"):
        if name in cfg:
            asset = audio.base / cfg[name]
            if asset.is_file():
                report["scoring_inputs"][name] = hashlib.sha256(asset.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    print(json.dumps({t: v["score"] for t, v in report["tasks"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
