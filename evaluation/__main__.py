import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from llm_ttsbench.chat import save
from prompts import GENERATION, TASKS
from utils.manifest import load_manifest
from utils.run_archive import INTERNAL_TASK, RunArchive

from .backends import AudioScorers
from .runner import evaluate
from .tts import PROTOCOLS


def main(fixed_task=None):
    p = argparse.ArgumentParser(
        description="Score one archived benchmark run on the frozen manifest"
    )
    p.add_argument("manifest", type=Path)
    location = p.add_mutually_exclusive_group()
    location.add_argument("--run-dir", type=Path, help="Read a historical task/id run or an understanding run")
    location.add_argument("--runs-root", type=Path, help="Generation archive root (default: runs)")
    p.add_argument("--model", help="Model directory name in the generation archive")
    p.add_argument("--renderer", help="Renderer directory name (default: griffin-lim)")
    p.add_argument("--case-id", help="Select one original ID or archive case ID")
    p.add_argument("--data-root", type=Path, help="Root for relative reference audio paths")
    p.add_argument("--config", type=Path, help="Scoring model paths and calibration file")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tts-gt-baseline", type=Path, help=argparse.SUPPRESS)
    p.add_argument(
        "--tts-protocol", choices=tuple(PROTOCOLS),
        help="Basic TTS metric set (default v2: BAK/NISQA/UTMOSv2; v1: OVRL/SQUIM-PESQ; legacy: 60/20/20)",
    )
    p.add_argument("--instruct-tts-protocol", choices=("v1",), help="Single-output, three-tier APS protocol")
    if fixed_task is None:
        p.add_argument("--task", choices=sorted(TASKS.keys() | INTERNAL_TASK.keys()), action="append")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text()) if args.config else {}
    if args.tts_protocol is not None:
        cfg["tts_protocol"] = args.tts_protocol
    if fixed_task == "instruct_tts" or args.instruct_tts_protocol is not None:
        cfg["instruct_tts_protocol"] = "v1"
    rows = load_manifest(args.manifest, [fixed_task] if fixed_task else args.task, selected_case=args.case_id)
    audio = AudioScorers(cfg, base=args.config.parent if args.config else ".")
    archive = None
    if args.run_dir:
        if args.model or args.renderer:
            p.error("Use --runs-root with --model/--renderer, or --run-dir alone for an old run")
    else:
        if not args.model or any(row["task"] not in GENERATION for row in rows):
            p.error("Select a generation --model or supply --run-dir for a historical/understanding run")
        archive = RunArchive(args.runs_root or Path("runs"), args.model, args.renderer or "griffin-lim")
    report = evaluate(rows, args.data_root or args.manifest.parent,
                      archive.root if archive else args.run_dir, audio, archive=archive)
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
        "instrument_library", "tts_utmos_checkpoint",
        "svs_singmos_weights", "instruct_tts_controls", "instruct_tts_reviews",
        "instruct_deear_inference",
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
