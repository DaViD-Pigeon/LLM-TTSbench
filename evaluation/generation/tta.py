from evaluation.metrics import macro, unit


def score(case, wav, ctx):
    group = case["dataset"]
    if wav is None:
        return {"dataset": group, "score": 0.0}
    cosine = ctx.audio.clap(wav, case["input"]["description"])
    beauty = ctx.audio.aesthetic(wav)
    return {
        **beauty,
        "dataset": group,
        "clap_cosine": cosine,
        "score": 100 * (0.70 * unit(cosine) + 0.30 * beauty["aesthetic"]),
    }


def aggregate(rows):
    return macro(rows, "dataset", ("FSD50K", "AudioCaps"))
