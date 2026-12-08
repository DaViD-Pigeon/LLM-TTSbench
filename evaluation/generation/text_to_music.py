from evaluation.metrics import mean, unit


def score(case, wav, ctx):
    if wav is None:
        return {"score": 0.0}
    cfg = ctx.audio.config
    if cfg.get('music_protocol') != 'legacy-clap' and ('rubric' in case or 'music_measurements' in cfg):
        return ctx.audio.music.score(case, wav)
    cosine = ctx.audio.clap(wav, case["input"]["description"], music=True)
    beauty = ctx.audio.aesthetic(wav)
    return {
        **beauty,
        "clap_cosine": cosine,
        "score": 100 * (0.50 * unit(cosine) + 0.50 * beauty["aesthetic"]),
    }


def aggregate(rows):
    return {"score": mean(r["score"] for r in rows)}
