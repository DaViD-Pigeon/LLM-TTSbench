"""Render validated numeric inputs, then apply the same post-processing to every new engine."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

import engines

FS = 48000
ENGINES = (
    "praat",
    "csound",
    "vtl",
    "vtl-native",
    "world",
    "supercollider-general",
    "csound-general",
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def csound_profile(run, engine, case_id):
    if engine not in ("csound", "csound-general"):
        return None
    task = None
    manifest = run / "probes.json"
    if engine == "csound-general" and manifest.is_file():
        probes = json.loads(manifest.read_text())
        task = next((row["task"] for row in probes if row["id"] == case_id), None)
    return {
        "orchestra_sha256": hashlib.sha256(
            engines.csound_orchestra(allow_frication=task == "tta").encode()
        ).hexdigest(),
        "frication": task == "tta",
        "allow_impacts": task in ("tta", "text_to_music", "score_to_instrument"),
    }


def mix(wave, fs, master, wet, rt, *, allow_silence=False):
    wave = np.asarray(wave, dtype=np.float64)
    if (
        wave.ndim != 1
        or not 5000 <= len(wave) <= fs * 11
        or not np.isfinite(wave).all()
    ):
        raise ValueError("invalid renderer waveform")
    g = math.gcd(fs, FS)
    y = resample_poly(wave, FS // g, fs // g) if fs != FS else wave.copy()
    peak = float(abs(y).max())
    if peak < 1e-10:
        if not (allow_silence and peak == 0):
            raise ValueError("invalid or silent renderer waveform")
        # A legacy score can consist entirely of discarded frication events.
        tail = round(rt * 1.15 * FS) - 1 if wet else round(0.25 * FS)
        return np.pad(y, (0, tail)), peak
    y = y / peak
    if wet:
        rng = np.random.default_rng(347)
        t = np.arange(round(rt * 1.15 * FS)) / FS
        ir = rng.normal(size=len(t)) * np.exp(-np.log(1000) * t / rt)
        ir[: round(0.018 * FS)] = 0
        ir /= np.sqrt(np.dot(ir, ir))
        echo = fftconvolve(y, ir)
        y = (1 - wet) * np.pad(y, (0, len(echo) - len(y))) + wet * echo
    else:
        y = np.pad(y, (0, round(0.25 * FS)))
    # Fix the final peak from the model's own master control for all engines.
    y *= 0.80 * 10 ** (master / 20) / abs(y).max()
    return y, peak


def run_case(run, repo, engine, path, config):
    response = json.loads((path / "response.json").read_text())
    control_file = path / "controls.json"
    control = json.loads(control_file.read_text())
    extract = json.loads((path / "extract.json").read_text())
    if response["output_sha256"] != digest(path / "output.txt") or extract[
        "controls_sha256"
    ] != digest(control_file):
        raise ValueError("input integrity mismatch")
    profile = csound_profile(run, engine, path.name)
    with tempfile.TemporaryDirectory(prefix="native-dry-") as tmp:
        out = Path(tmp) / "dry.wav"
        if profile is not None:
            y, fs = engines.csound(
                path, control, config, out, engine == "csound-general",
                allow_impacts=profile["allow_impacts"],
                allow_frication=profile["frication"],
            )
        elif engine == "supercollider-general":
            y, fs = engines.supercollider(path, control, config, out, run, repo)
        else:
            y, fs = getattr(engines, "vtl" if engine == "vtl-native" else engine)(
                path, control, config, out
            )
        y, peak = mix(
            y, int(fs), control["master_db"], control["wet"], control["rt60"],
            allow_silence=profile is not None,
        )
    destination = run / "listening" / path.name / (engine + ".wav")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".wav", delete=False) as wav:
        temp = Path(wav.name)
    sf.write(temp, y, FS, subtype="PCM_16")
    temp.replace(destination)
    return {
        "status": "ok",
        "input_sha256": response["output_sha256"],
        "controls_sha256": extract["controls_sha256"],
        "audio_sha256": digest(destination),
        **({"csound": profile} if profile is not None else {}),
        "native_rate": fs,
        "native_peak": peak,
        "sample_rate": FS,
        "seconds": len(y) / FS,
        "master_db": control["master_db"],
        "wet": control["wet"],
        "rt60": control["rt60"],
        "output_peak": float(abs(y).max()),
        "world_npz_sha256": digest(path / "world.npz") if engine == "world" else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--engine", action="append", choices=ENGINES)
    parser.add_argument("--id", action="append")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render using the supplied native engine installation.",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for engine in args.engine or ENGINES:
        for p in sorted((args.run / engine / "trials").glob("*")):
            if args.id and p.name not in args.id:
                continue
            if not (p / "controls.json").exists():
                continue
            report = p / "render.json"
            if report.exists() and not args.force:
                cache = json.loads(report.read_text())
                audio = args.run / "listening" / p.name / (engine + ".wav")
                if (
                    cache.get("status") == "ok"
                    and cache.get("csound") == csound_profile(args.run, engine, p.name)
                    and audio.is_file()
                    and cache["audio_sha256"] == digest(audio)
                    and cache["controls_sha256"] == digest(p / "controls.json")
                ):
                    continue
            try:
                result = run_case(args.run, args.repo, engine, p, config)
            except (ValueError, KeyError, OSError, TypeError, RuntimeError, IndexError) as exc:
                result = {"status": "render_failed", "error": str(exc)}
            save(report, result)
            print(engine, p.name, result["status"], result.get("error", "")[-250:], flush=True)
