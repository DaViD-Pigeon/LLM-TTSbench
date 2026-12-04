from evaluation.events import note_score, overlaps
from evaluation.metrics import macro


def score(case, wav, ctx):
    notes = case["input"]["notes"]
    ref = case.get("reference", {})
    group = ref.get(
        "polyphony",
        "poly" if overlaps(notes) or len({n["instrument"] for n in notes}) > 1 else "mono",
    )
    if wav is None:
        return {"group": group, "score": 0.0}
    prediction = ctx.audio.instruments(wav)
    strict = note_score(notes, prediction, instrument=True, offset=True)
    pitch = note_score(notes, prediction)
    beauty = ctx.audio.aesthetic(wav)
    return {
        **beauty,
        "group": group,
        "notes": prediction,
        "instrument_note": strict,
        "pitch_onset": pitch,
        "score": 100 * (0.65 * strict["f1"] + 0.20 * pitch["f1"] + 0.15 * beauty["aesthetic"]),
    }


def aggregate(rows):
    return macro(rows, "group", ("mono", "poly"))
