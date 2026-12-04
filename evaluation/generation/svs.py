from evaluation.acoustics import RATE, STEP, f0_frame_error, pitch_track, singing_notes
from evaluation.events import note_score
from evaluation.metrics import LANGUAGES, edit_counts, language, macro, unit
from llm_ttsbench.audio import read_at_rate


def score(case, wav, ctx):
    fields, ref = case["input"], case["reference"]
    lang = language(fields["language"])
    if wav is None:
        return {"language": lang, "score": 0.0}
    if "f0_hz" in ref:
        if abs(float(ref["f0_hop_s"]) - STEP) > 1e-8:
            raise ValueError("Reference F0 must be on the 10 ms grid starting at zero")
        reference_f0 = ref["f0_hz"]
    else:
        reference_f0 = pitch_track(read_at_rate(ctx.base / ref["audio"], RATE))
    heard = ctx.audio.transcript(wav, lang)
    # Lyrics are scored in characters for both languages, ignoring punctuation and word boundaries.
    edits, count = edit_counts(fields["lyrics"], heard, "zh")
    track = pitch_track(read_at_rate(wav, RATE))
    notes = note_score(fields["notes"], singing_notes(track), offset=True)
    ffe = f0_frame_error(reference_f0, track)
    beauty = ctx.audio.aesthetic(wav)
    return {
        **beauty,
        "language": lang,
        "transcript": heard,
        "lyric_cer": edits / count,
        "note": notes,
        "ffe": ffe,
        "score": 100
        * (
            0.35 * unit(1 - edits / count)
            + 0.30 * notes["f1"]
            + 0.20 * (1 - ffe)
            + 0.15 * beauty["aesthetic"]
        ),
    }


def aggregate(rows):
    return macro(rows, "language", LANGUAGES)
