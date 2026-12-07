from evaluation.acoustics import RATE, STEP, f0_frame_error, pitch_track, singing_notes
from evaluation.events import note_score
from evaluation.metrics import LANGUAGES, edit_counts, language, macro, unit
from llm_ttsbench.audio import read_at_rate


def _legacy_score(case, wav, ctx):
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


def score(case, wav, ctx):
    from utils.voice_parts import target_voice_gender

    fields = case["input"]
    target = target_voice_gender(fields)
    if target is None:
        return _legacy_score(case, wav, ctx)
    from evaluation.rosvot import score_notes
    from evaluation.singing import VOICE_GENDER_PROTOCOL, lyric_errors, reduce_svs
    import numpy as np
    lang = language(fields["language"])
    wave = None if wav is None else read_at_rate(wav, RATE)
    if wave is None or not np.any(wave):
        return {"language": lang, "scoring_protocol": VOICE_GENDER_PROTOCOL, "quality_50": 0.0, "adherence_50": 0.0,
                "score": 0.0, "components": dict.fromkeys(("ce","singmos","lyric_cer","raw_pitch_accuracy","voice_gender"),0.0)}
    heard = ctx.audio.svs_transcript(wave, lang)
    lyric = lyric_errors(fields["lyrics"], heard, lang)
    f0 = pitch_track(wave)
    pitch = score_notes(fields["notes"], ctx.audio.svs_rosvot.transcribe([wav])[0], len(wave))
    timbre = ctx.audio.svs_voice_gender.predict(wave, f0)
    quality = {"ce": ctx.audio.aesthetic(wav)["ce"], "singmos": ctx.audio.singmos(wave)}
    return {**reduce_svs(quality, lyric, pitch, target, timbre["predicted"]), **quality,
            "language": lang, "scoring_protocol": VOICE_GENDER_PROTOCOL, "transcript": heard, "lyric_cer": lyric["cer"],
            "raw_pitch_accuracy": pitch["rpa"], "pitch_evidence": pitch, "lyric_evidence": lyric,
            "target_voice_gender": target, "voice_evidence": timbre}


def aggregate(rows):
    if len({r.get("scoring_protocol", "legacy") for r in rows}) > 1:
        raise ValueError("Separate historical SVS prompts from voice-conditioned SVS prompts")
    return macro(rows, "language", LANGUAGES)
