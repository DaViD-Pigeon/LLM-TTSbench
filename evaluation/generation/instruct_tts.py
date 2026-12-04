from evaluation.metrics import LANGUAGES, language, macro, mean

from .tts import speech_metrics

ATTRIBUTES = ("gender", "rate", "loudness", "pitch", "reverb")


def score(case, wav, ctx):
    lang = language(case["input"]["language"])
    control = case["reference"]["control"]
    attribute = control["attribute"]
    if attribute not in (*ATTRIBUTES, "complex"):
        raise ValueError(f"Unexpected instruction attribute {attribute}")
    group = {"language": lang, "attribute": attribute}
    if wav is None:
        return {**group, "score": 0.0}
    m = speech_metrics(case, wav, ctx)
    if attribute == "complex":
        adherence = ctx.audio.complex_instruction(wav, case["input"]["instruction"])
    elif attribute != "gender" and "range" not in control:
        partner = ctx.partner_wav(case)
        adherence = ctx.audio.instruction(wav, control, partner) if partner is not None else 0.0
    else:
        adherence = ctx.audio.instruction(wav, control)
    return {
        **group,
        **m,
        "adherence": adherence,
        "score": 100 * (0.40 * m["C"] + 0.10 * m["D"] + 0.10 * m["P"] + 0.40 * adherence),
    }


def aggregate(rows):
    groups = {
        lang: macro(
            [x for x in rows if x["language"] == lang and x["attribute"] in ATTRIBUTES],
            "attribute",
            ATTRIBUTES,
        )
        for lang in LANGUAGES
    }
    advanced = [x for x in rows if x["attribute"] == "complex"]
    values = [g["score"] for g in groups.values()]
    return {
        "score": mean(values) if None not in values else None,
        "languages": groups,
        "challenge": macro(advanced, "language", LANGUAGES) if advanced else None,
    }
