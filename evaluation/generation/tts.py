from evaluation.metrics import LANGUAGES, edit_counts, language, macro, unit


def speech_metrics(case, wav, ctx):
    fields = case["input"]
    lang = language(fields["language"])
    heard = ctx.audio.transcript(wav, lang)
    edits, count = edit_counts(fields["text"], heard, lang)
    raw = ctx.audio.quality(wav)
    quality = ctx.audio.normalized_quality(raw, lang)
    return {
        "transcript": heard,
        "error_rate": edits / count,
        "edits": edits,
        "units": count,
        "C": unit(1 - edits / count),
        "D": quality["dnsmos_ovrl"],
        "P": quality["squim_pesq"],
        **raw,
    }


def score(case, wav, ctx):
    lang = language(case["input"]["language"])
    if wav is None:
        return {"language": lang, "score": 0.0}
    m = speech_metrics(case, wav, ctx)
    return {**m, "language": lang, "score": 100 * (0.6 * m["C"] + 0.2 * m["D"] + 0.2 * m["P"])}


def aggregate(rows):
    return macro(rows, "language", LANGUAGES)
