"""Convert waveforms to inspectable Python and render magnitude grids using Griffin–Lim."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import correlate, find_peaks, resample_poly, stft
import soundfile as sf
import torch

from .chat import model_text, save
from .config import GENERATIVE_TASKS, INPUT_GRIDS, LEGACY, SPECTRUM_GRIDS, cases

RATE = SPECTRUM_GRIDS[LEGACY].rate
HOP = SPECTRUM_GRIDS[LEGACY].hop
FFT = SPECTRUM_GRIDS[LEGACY].fft
GAIN = .25
DECODER = "griffin-lim"
DECODER_LABEL = "Griffin–Lim 48 kHz"
PHASE_SEED = 0


def read_at_rate(file, target_rate):
    data, sr = sf.read(file, dtype="float32", always_2d=True)
    from math import gcd
    factor = gcd(sr, target_rate)
    return resample_poly(data.mean(axis=1), target_rate // factor, sr // factor)

def read_16k(file):
    return read_at_rate(file, 16000)

def quantize(wave):
    _, _, spectrum = stft(wave, fs=16000, nperseg=384, noverlap=320, nfft=1024,
                          window="hann", boundary="zeros", padded=True)
    mag = np.abs(spectrum[:-1])
    mag = np.pad(mag, ((0,0), (0, -mag.shape[1] % 4)), mode="edge")
    pooled = np.sqrt(np.mean(mag.reshape(128, 4, -1, 4) ** 2, axis=(1,3)))
    return encode_magnitude(pooled)

def encode_magnitude(magnitude):
    peak = float(magnitude.max())
    if peak <= 1e-8:
        raise ValueError("The source is silent")
    levels = np.rint(20 * np.log10(np.maximum(magnitude, 1e-12) / peak) / 7 + 9)
    return levels.clip(0, 9).astype(np.uint8).T, peak

def native8k_quantize(file):
    waveform = torch.from_numpy(read_at_rate(file, RATE))[None, None]
    padding = (FFT - HOP) // 2
    padded = torch.nn.functional.pad(waveform, (padding, padding), mode="reflect")[:, 0]
    spectrum = torch.stft(
        padded, FFT, HOP, window=torch.hann_window(FFT), center=False, return_complex=True
    ).abs()[0].numpy()
    return encode_magnitude(spectrum[:INPUT_GRIDS["native8k"]["bins"]])

def native8k_expand(q, peak):
    band = peak * 10 ** ((q.T.astype(np.float32) - 9) * (7 / 20))
    magnitude = np.zeros((FFT // 2 + 1, q.shape[0]), dtype=np.float32)
    magnitude[:band.shape[0]] = band
    return magnitude

def code_string(q, peak, profile="pooled"):
    grid = INPUT_GRIDS[profile]
    if q.ndim != 2 or q.shape[1] != grid["bins"]:
        raise ValueError("Magnitude grid and input profile disagree")
    rows = "\n".join('        "' + ''.join(map(str, row)) + '",' for row in q)
    return f"""import numpy as np

frame_hop_ms = {grid["frame_ms"]}
frequency_cell_hz = {grid["bin_hz"]}
relative_db_step = 7
peak_amplitude = {peak:.9g}

def draw():
    frames = (
{rows}
    )
    levels = np.array([[int(digit) for digit in row] for row in frames])
    db = (levels - 9) * relative_db_step
    return (peak_amplitude * 10.0 ** (db / 20.0)).T
"""

def expand(q, peak):
    amplitude = peak * (FFT / 2) * 10 ** ((q.T.astype(np.float32) - 9) * (7 / 20))
    freq = (np.arange(128) + .375) * 62.5
    time = np.arange(len(q)) * .016 + .006
    times = np.arange(round(len(q) * 1.6)) * .01
    hz = np.arange(1025) * (RATE / FFT)
    x, y = np.meshgrid(np.minimum(hz, freq[-1]), np.minimum(times, time[-1]), indexing="ij")
    x = np.maximum(x, freq[0])
    y = np.maximum(y, time[0])
    out = RegularGridInterpolator((freq, time), amplitude)((x, y)).astype(np.float32)
    out[hz >= 8000] = 0
    return out

def spectrum_image(path, magnitude, db_floor=None):
    f_bins = 513
    db = 20 * np.log10(np.maximum(magnitude[:f_bins], 1e-5))
    scale = (db + 54) / 89 if db_floor is None else (db - db_floor) / -db_floor
    scale = np.clip(scale, 0, 1)[::-1]
    stops = [0.0, .30, .62, .86, 1]
    colors = np.array([[11,24,31], [25,64,70], [22,153,137], [246,188,80], [255,250,221]])
    rgb = np.stack([np.interp(scale, stops, row) for row in colors.T], axis=-1)
    Image.fromarray(rgb.astype(np.uint8)).save(path)

def pitch(wave, rate=RATE):
    frame, hop = rate // 20, rate // 50
    level_window = rate // 100
    depth = np.sqrt(np.max(np.convolve(wave ** 2, np.ones(level_window) / level_window, mode="valid")))
    lags = np.arange(rate//430, rate//65 + 1)
    pitches = []
    for start in range(0, wave.size-frame, hop):
        a = wave[start:start+frame].astype(np.float64)
        a -= a.mean()
        if np.sqrt(np.mean(a**2)) < max(.001, depth*.1):
            continue
        energy = np.r_[0, np.cumsum(a*a)]
        strength = correlate(a,a,method="fft")[frame-1+lags] / np.maximum(
            np.sqrt(energy[frame-lags]*(energy[-1]-energy[lags])), 1e-9)
        peaks, _ = find_peaks(strength)
        if len(peaks) and np.max(strength[peaks]) > .65:
            candidates = peaks[strength[peaks] >= .9*np.max(strength[peaks])]
            pitches.append(rate/lags[candidates[0]])
    return round(float(np.median(pitches)), 1) if len(pitches) >= 5 else None

def evaluate_wave(wave, speech, rate=RATE):
    hop = rate // 100
    shape = wave.size // hop
    rms = np.sqrt(np.mean(wave[:shape*hop].reshape(shape,hop)**2, axis=1))
    rel_db = 20*np.log10(np.maximum(rms,1e-8)/max(rms.max(),1e-8))
    active = np.flatnonzero(rel_db >= -26)
    strong = np.flatnonzero(rel_db >= -13)
    edges = np.flatnonzero(np.diff(np.r_[False, rel_db >= -26, False].astype(int)))
    metrics = dict(seconds=round(wave.size/rate,3), rms_dbfs=round(float(20*np.log10(max(np.sqrt(np.mean(wave**2)), 1e-8))),1),
                   peak=round(float(np.max(np.abs(wave))),5),
                   active_intervals_s=[[x/100,y/100] for x,y in edges.reshape(-1,2) if y-x>=2])
    if speech and active.size:
        metrics["active_span_s"] = round((active[-1]+1-active[0])/100,2)
        metrics["active_rms_dbfs"] = round(float(20*np.log10(np.sqrt(np.mean(rms[active]**2)))),1)
        metrics["median_f0_hz"] = pitch(wave, rate)
        metrics["tail_150ms_relative_db"] = (
            round(float(20*np.log10(max(np.sqrt(np.mean(rms[strong[-1]+4:strong[-1]+19]**2)), 1e-8)/rms.max())),1)
            if strong.size and strong[-1]+19 <= rms.size else None
        )
    return metrics

@torch.inference_mode()
def griffin_lim(magnitude, iterations=None, *, profile=LEGACY):
    grid = SPECTRUM_GRIDS[profile]
    valid_bins = {grid.bins, grid.fft + 1} if profile == LEGACY else {grid.bins}
    if magnitude.ndim != 2 or magnitude.shape[0] not in valid_bins or magnitude.shape[1] < 2:
        raise ValueError(f"Invalid linear STFT magnitude shape {magnitude.shape}")
    if not np.isfinite(magnitude).all() or magnitude.min() < 0 or magnitude.max() <= 0:
        raise ValueError("Expected a nonnegative, finite, non-silent magnitude")
    fft = 2 * (magnitude.shape[0] - 1)
    mag = torch.as_tensor(magnitude, dtype=torch.float32)
    window = torch.hann_window(grid.window)
    length = (mag.shape[1] - 1) * grid.hop
    rng = torch.Generator().manual_seed(PHASE_SEED)
    phase = torch.rand(mag.shape, generator=rng) * (2 * torch.pi)
    spec = torch.polar(mag, phase)

    def inverse(spectrum):
        return torch.istft(spectrum, fft, grid.hop, win_length=grid.window, window=window, length=length)

    previous = 0.0
    momentum = grid.momentum / (1 + grid.momentum)
    for _ in range(grid.iterations if iterations is None else iterations):
        est = torch.stft(inverse(spec), fft, grid.hop, win_length=grid.window, window=window,
                         pad_mode="constant", return_complex=True)
        update = est - momentum * previous if momentum else est
        spec = mag * update / update.abs().clamp_min(1e-8)
        previous = est
    wave = inverse(spec).numpy()
    if not np.isfinite(wave).all() or np.max(np.abs(wave)) <= 1e-7:
        raise ValueError("Invalid or silent Griffin–Lim waveform")
    return wave

def render_spectrum(folder, magnitude, speech, *, profile=LEGACY, frame_range=None):
    grid = SPECTRUM_GRIDS[profile]
    wave = griffin_lim(magnitude, profile=profile) * (GAIN * grid.magnitude_reference)
    stride = (magnitude.shape[0] - 1) // (grid.bins - 1)
    spectrum_image(folder / "spectrum.png", magnitude[::stride], grid.db_floor)
    pcm = np.clip(wave, -.999, .999)
    target = folder / "audio.wav"
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".wav", delete=False) as f:
        temp = Path(f.name)
    try:
        sf.write(temp, pcm, grid.rate, subtype="PCM_16")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    report = evaluate_wave(pcm, speech, grid.rate)
    low, high = frame_range or ((80 if profile == LEGACY else grid.min_frames), grid.max_frames)
    report.update(decoder=DECODER, iterations=grid.iterations, momentum=grid.momentum,
                  phase_seed=PHASE_SEED, common_gain=GAIN, magnitude_reference=grid.magnitude_reference,
                  spectrum_profile=profile, sample_rate=grid.rate, spectrum_db_floor=grid.db_floor,
                  fft_size=2 * (magnitude.shape[0] - 1), window_samples=grid.window, hop_samples=grid.hop,
                  audio_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  unclipped_peak=float(np.max(np.abs(wave))),
                  clipped_samples=int(np.count_nonzero(np.abs(wave) >= .999)),
                  magnitude_shape=list(magnitude.shape),
                  duration_in_prompt_range=low <= magnitude.shape[1] <= high)
    save(folder / "render.json", report)
    return report

def current_render(folder, profile=None):
    metadata = folder / "render.json"
    wav = folder / "audio.wav"
    if not metadata.is_file() or not wav.is_file():
        return False
    report = json.loads(metadata.read_text())
    rendered_profile = report.get("spectrum_profile", LEGACY)
    grid = SPECTRUM_GRIDS.get(rendered_profile)
    return (
        grid is not None and (profile is None or profile == rendered_profile)
        and report.get("decoder") == DECODER and report.get("iterations") == grid.iterations
        and report.get("momentum", 0.0) == grid.momentum
        and report.get("magnitude_reference", 1.0) == grid.magnitude_reference
        and report.get("sample_rate", RATE) == grid.rate
        and report.get("phase_seed") == PHASE_SEED and report.get("common_gain") == GAIN
        and report.get("audio_sha256") == hashlib.sha256(wav.read_bytes()).hexdigest()
    )

def input_magnitude(folder, profile):
    grid = INPUT_GRIDS[profile]
    tree = ast.parse((folder / "spectrum.py").read_text())
    values = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body if isinstance(node, ast.Assign)
    }
    drawing = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "draw")
    frames = ast.literal_eval(drawing.body[0].value)
    if (values["frame_hop_ms"] != grid["frame_ms"] or values["frequency_cell_hz"] != grid["bin_hz"]
            or values["relative_db_step"] != 7 or not frames
            or any(len(frame) != grid["bins"] or not frame.isascii() or not frame.isdecimal() for frame in frames)):
        raise ValueError(f"Unexpected input spectrum layout at {folder}")
    levels = np.array([list(frame) for frame in frames], dtype=np.uint8)
    reconstruct = native8k_expand if profile == "native8k" else expand
    return reconstruct(levels, values["peak_amplitude"])

def rerender_inputs(run):
    for folder in sorted((run / "inputs").glob("*")):
        if not (folder / "spectrum.py").is_file() or current_render(folder):
            continue
        metadata = json.loads((folder / "source.json").read_text())
        render_spectrum(folder, input_magnitude(folder, metadata.get("grid_profile", "pooled")), True)
        print("input", folder.name, flush=True)

def prepare(run, profile="pooled"):
    fish = run / "fish"
    metadata = json.loads((fish / "synthesis.json").read_text())
    for task in ("asr", "qa"):
        for row in cases()[task]:
            source = fish / f"{row['id']}.wav"
            result = metadata["outputs"][row["id"]]
            if hashlib.sha256(source.read_bytes()).hexdigest() != result["sha256"] or result["text"] != row["text"]:
                raise ValueError(f"Fish source manifest mismatch {row['id']}")
            folder = run / "inputs" / row["id"]
            folder.mkdir(parents=True, exist_ok=True)
            source_record = folder / "source.json"
            if (folder / "spectrum.py").exists():
                previous = json.loads(source_record.read_text()) if source_record.is_file() else {}
                if previous.get("grid_profile", "pooled") != profile:
                    raise ValueError("Use a fresh run directory for a different input grid")
            if profile == "native8k":
                q, peak = native8k_quantize(source)
                reconstruct = native8k_expand
            else:
                q, peak = quantize(read_16k(source))
                reconstruct = expand
            (folder / "spectrum.py").write_text(code_string(q, peak, profile))
            save(source_record, {**result, "grid_profile": profile})
            render_spectrum(folder, reconstruct(q, float(f"{peak:.9g}")), True)
            print("input", row["id"], flush=True)

def render_all(run, existing_only=False):
    for file in sorted((run / "trials").glob("*/*/response.json")):
        folder = file.parent
        response = json.loads(file.read_text())
        task = response["task"]
        array = folder / "magnitude.npy"
        if task not in GENERATIVE_TASKS or response["status"] != "ok":
            continue
        profile = response.get("spectrum_profile", LEGACY)
        if current_render(folder, profile):
            continue
        if existing_only and not array.is_file():
            continue
        try:
            grid = SPECTRUM_GRIDS[profile]
            if not array.is_file():
                text = model_text((folder / "output.txt").read_text())
                fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
                model_code = fence[1] if fence else text
                (folder / "drawing.py").write_text(model_code.rstrip() + "\n")
                with tempfile.TemporaryDirectory(prefix="spectral-render-") as temp:
                    draft = Path(temp) / "magnitude.npy"
                    command = [
                        sys.executable, "-I", str(Path(__file__).with_name("draw.py").resolve()),
                        str(folder.resolve() / "drawing.py"), str(draft), "--bins", str(grid.bins),
                        "--min-frames", str(grid.min_frames), "--max-frames", str(grid.max_frames),
                    ]
                    if grid.db_floor is not None:
                        command += ["--db-floor", str(grid.db_floor)]
                    result = subprocess.run(command, cwd=temp, env={"PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1"},
                        capture_output=True, text=True, timeout=25)
                    if result.returncode:
                        raise ValueError((result.stderr.strip() or "Drawing process failed").splitlines()[-1])
                    spectrum = np.load(draft, allow_pickle=False)
                    if grid.db_floor is not None:
                        spectrum = 10.0 ** (spectrum / 20.0)
                    np.save(array, spectrum, allow_pickle=False)
            else:
                spectrum = np.load(array, allow_pickle=False)
            render_spectrum(folder, spectrum, task != "tta", profile=profile)
            (folder / "render-error.json").unlink(missing_ok=True)
            print("rendered", folder.parent.name, folder.name, flush=True)
        except (KeyError, ValueError, OSError, subprocess.TimeoutExpired, RuntimeError) as error:
            save(folder / "render-error.json", {"type": type(error).__name__, "error": str(error)})
            print("render failure", folder.parent.name, folder.name, type(error).__name__, flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "replay-inputs", "render"))
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--grid", choices=INPUT_GRIDS, default="pooled",
                   help="ASR and QA spectrum profile for the prepare stage")
    p.add_argument("--existing-only", action="store_true", help="Render saved arrays without running model code")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.stage == "prepare":
        prepare(args.run, args.grid)
    elif args.stage == "replay-inputs":
        rerender_inputs(args.run)
    else:
        render_all(args.run, args.existing_only)

if __name__ == "__main__":
    main()
