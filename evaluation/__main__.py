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
from .tts import PROTOCOL_V1, PROTOCOL_V2


def main(fixed_task=None):
    p = argparse.ArgumentParser(
        description="Score one archived benchmark run on the frozen manifest"
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Scoring model paths and calibration file")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tts-gt-baseline", type=Path, help="Archived per-case GT quality JSONL")
    p.add_argument(
        "--tts-protocol", choices=("v1", "v2"),
        help="Basic TTS protocol (v2: BAK/NISQA/UTMOSv2; v1: OVRL/SQUIM-PESQ)",
    )
    p.add_argument("--instruct-tts-protocol", choices=("v1",), help="Single-output, three-tier APS protocol")
    if fixed_task is None:
        p.add_argument("--task", choices=TASKS, action="append")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text()) if args.config else {}
    if args.tts_gt_baseline is not None:
        cfg["tts_gt_baseline"] = str(args.tts_gt_baseline.resolve())
    if args.tts_protocol is not None:
        cfg["tts_protocol"] = PROTOCOL_V2 if args.tts_protocol == "v2" else PROTOCOL_V1
    if fixed_task == "instruct_tts" or args.instruct_tts_protocol is not None:
        cfg["instruct_tts_protocol"] = "v1"
    rows = load_manifest(args.manifest, [fixed_task] if fixed_task else args.task)
    if fixed_task == "tts" and any(not row.get("reference", {}).get("audio") for row in rows):
        p.error("Every basic TTS record must provide reference.audio")
    if cfg.get("instruct_tts_protocol") == "v1" and any(
        row["task"] == "instruct_tts" and not row.get("reference", {}).get("audio") for row in rows
    ):
        p.error("Every InstructTTS v1 record must provide reference.audio")
    audio = AudioScorers(cfg, base=args.config.parent if args.config else ".")
    report = evaluate(rows, args.manifest.parent, args.run_dir, audio)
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
        "essentia",
        "librosa",
        "pyloudnorm",
        "audiobox-aesthetics",
        "funasr",
        "modelscope",
        "zhconv",
        "s3prl",
        "opencc-python-reimplemented",
        "soundfile",
        "Pillow",
        "utmosv2",
        "swift-f0",
    ):
        try:
            report["packages"][name] = version(name)
        except PackageNotFoundError:
            continue
    report["scoring_inputs"] = {}
    for name in (
        "calibration", "instrument_library", "tts_gt_baseline", "tts_utmos_checkpoint",
        "svs_singmos_weights", "instruct_tts_controls", "instruct_tts_reviews",
        "instruct_tts_gt_baseline", "instruct_deear_inference",
    ):
        if name in cfg:
            asset = audio.base / cfg[name]
            if asset.is_file():
                with asset.open("rb") as stream:
                    report["scoring_inputs"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    print(json.dumps({t: v["score"] for t, v in report["tasks"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
