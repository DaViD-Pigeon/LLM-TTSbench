from evaluation.metrics import LANGUAGES, edit_counts, language, macro
from evaluation.tts import PROTOCOL_LEGACY
from evaluation.tts.overall_score import accuracy, legacy_quality


def speech_metrics(case, wav, ctx):
    fields = case["input"]
    lang = language(fields["language"])
    heard = ctx.audio.transcript(wav, lang)
    edits, count = edit_counts(fields["text"], heard, lang)
    raw = ctx.audio.quality(wav)
    dnsmos, pesq = legacy_quality(raw["dnsmos_ovrl"], raw["squim_pesq"])
    return {
        "transcript": heard,
        "error_rate": edits / count,
        "edits": edits,
        "units": count,
        "C": accuracy(edits / count),
        "D": dnsmos,
        "P": pesq,
        **raw,
    }


def score(case, wav, ctx):
    lang = language(case["input"]["language"])
    group = {"protocol": PROTOCOL_LEGACY, "language": lang}
    if wav is None:
        return {**group, "score": 0.0}
    m = speech_metrics(case, wav, ctx)
    return {**group, **m, "score": 100 * (0.6 * m["C"] + 0.2 * m["D"] + 0.2 * m["P"])}


def aggregate(rows):
    return {"protocol": PROTOCOL_LEGACY, **macro(rows, "language", LANGUAGES)}
