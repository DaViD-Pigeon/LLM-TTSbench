"""Renderer adapters. Only validated numbers and known native control names reach each engine."""

import ctypes as ct
import itertools
import math
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
DOUBLE = ct.POINTER(ct.c_double)


def execute(cmd, env=None, timeout=80):
    process = subprocess.run(
        list(map(str, cmd)), env=env, capture_output=True, text=True, timeout=timeout, check=False
    )
    if process.returncode:
        raise RuntimeError(
            f"exit {process.returncode}: {(process.stdout + process.stderr)[-1600:]}"
        )
    return process.stdout + process.stderr


def number(x):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite native parameter")
    return format(x, ".11g")


def praat(path, control, config, out):
    duration = float(control["duration"])
    tiers = control["tiers"]
    if (
        not 0.5 <= duration <= 8
        or not {"oral", "pitch", "voicing", "frication", "bypass"} <= tiers.keys()
    ):
        raise ValueError("incomplete KlattGrid")
    commands = [
        "form Save native KlattGrid audio",
        "sentence Output audio.wav",
        "endform",
        "random_initializeWithSeedUnsafelyButPredictably (347)",
        f'Create KlattGrid: "Native", 0, {number(duration)}, 4, 0, 0, 2, 0, 0, 0',
    ]
    scalars = {
        "pitch": "pitch",
        "voicing": "voicing amplitude",
        "frication": "frication amplitude",
        "bypass": "frication bypass",
        "aspiration": "aspiration amplitude",
        "open_phase": "open phase",
        "tilt": "spectral tilt",
    }
    for name, command in scalars.items():
        for time, val in tiers.get(name, []):
            commands.append(f"Add {command} point: {number(time)}, {number(val)}")
    for k in range(1, 5):
        for time, freq, bw in tiers["oral"][str(k)]:
            for quantity, v in (("frequency", freq), ("bandwidth", bw)):
                commands.append(
                    f"Add oral formant {quantity} point: {k}, {number(time)}, {number(v)}"
                )
    for time, freq, bw, db in tiers.get("fric2", []):
        for quantity, v in (("frequency", freq), ("bandwidth", bw), ("amplitude", db)):
            commands.append(
                f"Add frication formant {quantity} point: 2, {number(time)}, {number(v)}"
            )
    # Relative output is set by the harness, never by a model-supplied filename.
    commands += ["To Sound", "Save as WAV file: output$"]
    script = path / "voice.praat"
    script.write_text("\n".join(commands) + "\n")
    execute([config["praat"], "--run", script, out])
    return sf.read(out, dtype="float64")


def world(path, control, config, out):
    lib = ct.CDLL(str(config["world"]))
    fn = lib.Synthesis
    fn.argtypes = [
        DOUBLE,
        ct.c_int,
        ct.POINTER(DOUBLE),
        ct.POINTER(DOUBLE),
        ct.c_int,
        ct.c_double,
        ct.c_int,
        ct.c_int,
        DOUBLE,
    ]
    fn.restype = None
    with np.load(path / "world.npz", allow_pickle=False) as f:
        f0, sp, ap = (np.ascontiguousarray(f[k], dtype=np.float64) for k in ("f0", "sp", "ap"))
    n = len(f0)
    if f0.ndim != 1 or not 101 <= n <= 1601 or sp.shape != (n, 513) or ap.shape != sp.shape:
        raise ValueError("WORLD geometry")
    y = np.zeros((n - 1) * 120 + 1, np.float64)
    sp_ptrs = (DOUBLE * n)(*[r.ctypes.data_as(DOUBLE) for r in sp])
    ap_ptrs = (DOUBLE * n)(*[r.ctypes.data_as(DOUBLE) for r in ap])
    fn(
        f0.ctypes.data_as(DOUBLE),
        n,
        sp_ptrs,
        ap_ptrs,
        1024,
        5.0,
        24000,
        len(y),
        y.ctypes.data_as(DOUBLE),
    )
    return y, 24000


TIER = {
    "vowel": ("vowel-gestures", ""),
    "lip": ("lip-gestures", ""),
    "tip": ("tongue-tip-gestures", ""),
    "body": ("tongue-body-gestures", ""),
    "velic": ("velic-gestures", ""),
    "glottis": ("glottal-shape-gestures", ""),
    "f0": ("f0-gestures", "st"),
    "pressure": ("lung-pressure-gestures", "dPa"),
}


def vtl(path, control, config, out):
    tiers = control["tiers"]
    document = ET.Element("gestural_score")
    for key, (typ, unit) in TIER.items():
        sequence = ET.SubElement(document, "gesture_sequence", type=typ, unit=unit)
        if not 0.001 <= sum(float(row[0]) for row in tiers[key]) <= 8.05 and len(tiers[key]) > 0:
            raise ValueError(f"gesture duration in {key}")
        for event in tiers[key]:
            duration, value = event[:2]
            slope, tau = (0, 0.015) if len(event) == 2 else event[2:]
            is_neutral = value is None
            numeric = key in {"pressure", "f0", "velic"}
            target = (
                ("0" if numeric else "") if is_neutral else number(value) if numeric else str(value)
            )
            ET.SubElement(
                sequence,
                "gesture",
                value=target,
                slope=number(slope),
                duration_s=number(duration),
                time_constant_s=number(tau),
                neutral="1" if is_neutral else "0",
            )
    score = path / "voice.ges"
    ET.indent(document)
    ET.ElementTree(document).write(score, encoding="utf-8", xml_declaration=True)
    lib = ct.CDLL(str(config["vtl"]))
    lib.vtlInitialize.argtypes = [ct.c_char_p]
    lib.vtlGesturalScoreToAudio.argtypes = [
        ct.c_char_p,
        ct.c_char_p,
        DOUBLE,
        ct.POINTER(ct.c_int),
        ct.c_bool,
    ]
    lib.vtlGetGesturalScoreDuration.argtypes = [
        ct.c_char_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(ct.c_int),
    ]
    if lib.vtlInitialize(os.fsencode(config["speaker"])):
        raise RuntimeError("VTL speaker initialization failed")
    try:
        count = ct.c_int()
        name = os.fsencode(score)
        rc = lib.vtlGetGesturalScoreDuration(name, ct.byref(count), None)
        if rc:
            raise ValueError(f"VTL native gestural score rejected (code {rc})")
        capacity = count.value + 44100
        if not 44100 < capacity < 44100 * 12:
            raise ValueError("VTL native duration")
        y = np.zeros(capacity, np.float64)
        rc = lib.vtlGesturalScoreToAudio(
            name, b"", y.ctypes.data_as(DOUBLE), ct.byref(count), False
        )
        if rc or not 0 < count.value <= capacity:
            raise ValueError(f"VTL synthesis code={rc}, samples={count.value}")
        return y[: count.value], 44100
    finally:
        lib.vtlClose()


def csound_orchestra(*, allow_frication=False):
    source = (HERE / "native.orc").read_text()
    if allow_frication:
        source += "\n" + (HERE.parent / "tta_expansion/environment.orc").read_text()
    return source


def csound(path, control, config, out, general, *, allow_impacts=False, allow_frication=False):
    duration = float(control["duration"])
    if not 0.5 <= duration <= 8:
        raise ValueError("Csound duration")
    if allow_frication and not general:
        raise ValueError("Environmental frication requires a general Csound score")
    sizes = {30: 7, 31: 6, 32: 7, 33: 9, 34: 7} if general else {10: 12, 20: 7}
    if allow_frication:
        sizes.update({35: 12, 36: 12})
    events = []
    for row in control["events"]:
        if (
            row[0] not in sizes
            or len(row) != sizes[row[0]]
            or not -0.000001 <= row[1] <= duration + 0.000001
            or row[2] <= 0
        ):
            raise ValueError(f"Csound invalid score event {repr(row)[:150]}")
        fields = [number(v) for v in row]
        if row[0] == 20:
            continue
        if row[0] == 32 and allow_frication:
            # Preserve the noise envelope of legacy environmental scores.
            fields[0] = "37"
        elif row[0] in (32, 34):
            if not allow_impacts:
                continue
            # Old non-vocal scores used 32 for impacts. Send only a modal strike.
            fields[0] = "34"
        events.append((float(row[1]), "i " + " ".join(fields)))
    if not general:
        events.append((0, f"i 100 0 {number(duration)}"))
    text = "\n".join(s for _, s in sorted(events)) + "\nf 0 " + number(duration) + "\ne\n"
    score = path / "voice.sco"
    score.write_text(text)
    env = os.environ.copy()
    if config.get("csound_env"):
        env.update(config["csound_env"])
    orchestra = HERE / "native.orc"
    if allow_frication:
        orchestra = path / "environment.orc"
        orchestra.write_text(csound_orchestra(allow_frication=True))
    execute([config["csound"], "-d", "-m0", "-W", "-f", "-o", out, orchestra, score], env)
    return sf.read(out, dtype="float64")


SC_KEYS = {
    "sin": {"amp", "freq", "atk", "rel"},
    "form": {"amp", "f0", "freq", "bw", "atk", "rel"},
    "pluck": {"amp", "freq", "decay", "coef"},
    "impact": {"amp", "freq", "decay", "noise"},
    "hiss": {"amp", "freq", "bw", "atk", "rel"},
}


def supercollider(path, control, config, out, run, repo):
    sys.path.insert(0, str(repo / "examples/supercollider"))
    from render import message, score_file

    duration = float(control["duration"])
    if not 0.5 <= duration <= 8:
        raise ValueError("SC duration")
    start = 0.032
    definitions = [
        message("/d_load", str(run / "synthdefs" / (name + ".scsyndef"))) for name in SC_KEYS
    ]
    timeline = [(0, [message("/g_new", 1, 0, 0), *definitions])]
    notes = []
    for i, (at, name, span, values) in enumerate(control["events"]):
        if (
            name not in SC_KEYS
            or not set(values) <= SC_KEYS[name]
            or not 0 <= at <= duration
            or not 0 < span <= 10
        ):
            raise ValueError(f"invalid SC event {name}/{at}/{span}")
        params = [item for k, v in values.items() for item in (k, float(number(v)))]
        notes.append(
            (start + at, message("/s_new", name, 1000 + i, 0, 1, "span", float(span), *params))
        )
    for at, events in itertools.groupby(sorted(notes, key=lambda r: r[0]), lambda r: r[0]):
        timeline.append((at, [e[1] for e in events]))
    timeline.extend(
        [
            (start + duration, [message("/g_freeAll", 1)]),
            (start + duration + 0.01, [message("/n_free", 1)]),
            (start + duration + 0.025, [message("/c_set", 0, 0)]),
        ]
    )
    score = path / "native.osc"
    score_file(score, timeline)
    sc = Path(config["scsynth"])
    plugins = ["-U", str(sc.parent / "plugins")] if (sc.parent / "plugins").is_dir() else []
    log = execute(
        [
            sc,
            *plugins,
            "-D",
            "0",
            "-i",
            "0",
            "-o",
            "1",
            "-z",
            "16",
            "-N",
            score,
            "_",
            out,
            "48000",
            "WAV",
            "float",
        ]
    )
    if "FAILURE IN SERVER" in log:
        raise RuntimeError(log[-1200:])
    y, fs = sf.read(out, dtype="float64")
    return y[round(start * fs) : round((start + duration) * fs)], fs
