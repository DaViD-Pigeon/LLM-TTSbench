"""Run the official YPTF.MoE+Multi (noPS) checkpoint in an isolated Python process."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

EXPERIMENT = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
CHECKPOINT_SHA256 = "ae38e415c79efd5592dcb9b658cdb99ddb11d4c4e1eaa364cab04a052473fc25"
MODEL = "YourMT3+ YPTF.MoE+Multi (noPS)"
NOTE_FORMAT = "yourmt3-programs-v1"
MODEL_ARGS = (
    f"{EXPERIMENT}@last.ckpt", "-p", "2024", "-tk", "mc13_full_plus_256",
    "-dec", "multi-t5", "-nl", "26", "-enc", "perceiver-tf", "-sqr", "1",
    "-ff", "moe", "-wf", "4", "-nmoe", "8", "-kmoe", "2", "-act", "silu",
    "-epe", "rope", "-rp", "1", "-ac", "spec", "-hop", "300", "-atc", "1",
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def model_manifest(source, device, threads):
    code = [source / "model_helper.py", *sorted((source / "amt" / "src").rglob("*.py"))]
    return {
        "backend": MODEL, "checkpoint_sha256": CHECKPOINT_SHA256,
        "upstream_source_sha256": fingerprint({str(p.relative_to(source)): digest(p) for p in code}),
        "worker_sha256": digest(__file__), "device": device, "threads": threads,
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "torchaudio", "transformers", "pytorch-lightning", "numpy", "soundfile",
        )},
        "arguments": [*MODEL_ARGS, "-pr", "32", "-w", "0"],
    }


def load_model(source, model_dir, device, threads):
    # Run as `python -I` so upstream's `utils` cannot resolve to this repo's package.
    sys.path[:0] = [str(source / "amt" / "src"), str(source)]
    import torch
    from config.config import shared_cfg
    from model_helper import load_model_checkpoint

    torch.set_num_threads(threads)
    log_dir = model_dir / "logs"
    checkpoint = log_dir / "2024" / EXPERIMENT / "checkpoints" / "last.ckpt"
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint digest differs from the frozen official noPS weights")
    shared_cfg["WANDB"]["save_dir"] = str(log_dir)
    shared_cfg["WANDB"].pop("cache_dir", None)
    model = load_model_checkpoint([*MODEL_ARGS, "-pr", "32", "-w", "0"], device="cpu")
    return model.to(device).eval()


def transcribe(model, path):
    import soundfile as sf
    import torch
    import torchaudio
    from utils.audio import slice_padded_array
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes
    from utils.note2event import mix_notes

    wav, rate = sf.read(path, dtype="float32", always_2d=True)
    target_rate = model.audio_cfg["sample_rate"]
    frames = model.audio_cfg["input_frames"]
    mono = torch.from_numpy(wav.mean(axis=1, keepdims=True).T.copy())
    mono = torchaudio.functional.resample(mono, rate, target_rate)
    slices = slice_padded_array(mono.numpy(), frames, frames)
    audio_segments = torch.from_numpy(slices.astype("float32")).unsqueeze(1).to(model.device)
    with torch.inference_mode():
        predictions, _ = model.inference_file(bsz=8, audio_segments=audio_segments)

    starts = [frames * i / target_rate for i in range(len(audio_segments))]
    channels = []
    for channel in range(model.task_manager.num_decoding_channels):
        tokens = [batch[:, channel, :] for batch in predictions]
        bundles, _, _ = model.task_manager.detokenize_list_batches(tokens, starts, return_events=True)
        notes, _ = merge_zipped_note_events_and_ties_to_notes(bundles)
        channels.append(notes)
    return [
        {"program": int(note.program), "is_drum": bool(note.is_drum),
         "pitch": int(note.pitch), "onset": float(note.onset), "offset": float(note.offset)}
        for note in mix_notes(channels)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extra-site-packages", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.extra_site_packages:
        sys.path.insert(0, str(args.extra_site_packages.resolve()))
    jobs = json.loads(args.jobs.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()
    run = model_manifest(source, args.device, args.threads)
    bundle_sha256 = fingerprint(run)
    receipt = args.out / "model-run.json"
    if receipt.exists() and json.loads(receipt.read_text()) != run:
        raise ValueError("The output directory already belongs to another backend run")
    receipt.write_text(json.dumps(run, indent=2) + "\n")
    model = None
    for count, job in enumerate(jobs, 1):
        if digest(job["audio"]) != job["audio_sha256"]:
            raise ValueError(f"Input WAV changed for {job['id']}")
        target = args.out / f"{job['audio_sha256']}.json"
        if target.exists():
            prior = json.loads(target.read_text())
            if (prior["audio_sha256"], prior["backend_bundle_sha256"]) != (job["audio_sha256"], bundle_sha256):
                raise ValueError(f"Unexpected cached transcription for {job['id']}")
            continue
        if model is None:
            model = load_model(source, args.model_dir.resolve(), args.device, args.threads)
        notes = transcribe(model, job["audio"])
        row = {**job, "notes": notes, "checkpoint_sha256": CHECKPOINT_SHA256, "backend": MODEL,
               "backend_bundle_sha256": bundle_sha256, "note_format": NOTE_FORMAT}
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(row) + "\n")
        tmp.replace(target)
        print(f"{count}/{len(jobs)} {job['id']}: {len(notes)} notes", flush=True)


if __name__ == "__main__":
    main()
