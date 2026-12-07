"""Allowlisted task inputs and prompt rendering shared by every model transport."""

import json
import math
from pathlib import Path
from string import Template

from llm_ttsbench.chat import generation_grid_prompt
from llm_ttsbench.config import SPECTROBENCH, SPECTRUM_GRIDS

from .tts import spectrogram_python_api

ROOT = Path(__file__).parent
ESC10 = (
    "chainsaw",
    "clock_tick",
    "crackling_fire",
    "crying_baby",
    "dog",
    "helicopter",
    "rain",
    "rooster",
    "sea_waves",
    "sneezing",
)
GENERATION = {
    "tts": ("language", "text"),
    "instruct_tts": ("language", "text", "instruction"),
    "tta": ("description",),
    "text_to_music": ("description",),
    "score_to_instrument": ("notes",),
    "svs": ("language", "lyrics", "notes"),
}
UNDERSTANDING = {
    "asr": ("language",),
    "speech_qa": ("question", "options"),
    "event_classification": ("labels",),
    "sed": ("labels",),
    "scene_qa": ("question",),
    "music_transcription": (),
}
TASKS = {**GENERATION, **UNDERSTANDING}


def direction(task):
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    return "generation" if task in GENERATION else "understanding"


def frame_limits(fields):
    grid = SPECTRUM_GRIDS[SPECTROBENCH]
    duration = fields.get("duration_s")
    last_note = max((float(n["offset"]) for n in fields.get("notes", ())), default=0)
    if duration is None and last_note > (grid.max_frames - 1) * grid.hop / grid.rate:
        duration = last_note + 0.1
    if duration is None:
        return grid.min_frames, grid.max_frames
    seconds = float(duration)
    if not math.isfinite(seconds) or seconds <= 0 or seconds < last_note:
        raise ValueError("duration_s must be positive and cover the score")
    n = round(seconds * grid.rate / grid.hop) + 1
    if not grid.min_frames <= n <= 7501:
        raise ValueError("Explicit duration must fit 200–7501 frames (up to 30 seconds)")
    return n, n


def task_prompt(task, fields):
    area = direction(task)
    values = {}
    for key in TASKS[task]:
        value = fields[key]
        if key == "options":
            if (
                not isinstance(value, list)
                or not 2 <= len(value) <= 26
                or not all(isinstance(v, str) and v.strip() for v in value)
            ):
                raise ValueError("options must be a list of 2–26 nonempty strings")
            if len({v.strip().casefold() for v in value}) != len(value):
                raise ValueError("Multiple-choice options must be distinct")
            value = "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(value))
        elif key == "labels":
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(v, str) and v.strip() for v in value)
                or len(set(value)) != len(value)
            ):
                raise ValueError("labels must contain distinct, nonempty strings")
            if task == "event_classification" and set(value) != set(ESC10):
                raise ValueError("ESC-10 requires the ten official category names")
            value = json.dumps(value, ensure_ascii=False)
        elif key == "notes":
            from utils.annotations import validate_notes

            validate_notes(value, offset=True, instrument=task == "score_to_instrument")
            if not value:
                raise ValueError("A generation score must contain at least one note")
            permitted = (
                ("pitch", "onset", "offset", "instrument")
                if task == "score_to_instrument"
                else ("pitch", "onset", "offset", "lyric")
            )
            value = json.dumps(
                [{k: n[k] for k in permitted if k in n} for n in value],
                ensure_ascii=False,
                allow_nan=False,
            )
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"Empty or invalid {key} for {task}")
        values[key] = value
    if task == "tts":
        values["python_api"] = spectrogram_python_api()
    elif task == "svs":
        from utils.voice_parts import VOICE_GENDERS, target_voice_gender
        gender = target_voice_gender(fields)
        values["voice_condition"] = ""
        if gender is not None:
            desc = VOICE_GENDERS[gender][1]
            values["voice_condition"] = f" Use a {desc} throughout the phrase."
    template = Template((ROOT / area / f"{task}.txt").read_text(encoding="utf-8"))
    body = template.substitute(values)
    if area == "generation":
        low, high = frame_limits(fields)
        return generation_grid_prompt(low, high) + "\n\n" + body
    return body
