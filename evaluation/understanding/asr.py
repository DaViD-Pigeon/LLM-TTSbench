from evaluation.metrics import LANGUAGES, edit_counts, language, mean, unit


def score(case, answer, ctx=None):
    lang = language(case["input"]["language"])
    edits, count = edit_counts(case["reference"]["text"], answer, lang)
    return {
        "language": lang,
        "edits": edits,
        "units": count,
        "error_rate": edits / count,
        "score": 100 * unit(1 - edits / count),
    }


def aggregate(rows):
    rates = {}
    for lang in LANGUAGES:
        subset = [x for x in rows if x["language"] == lang]
        if subset:
            rates[lang] = sum(x["edits"] for x in subset) / sum(x["units"] for x in subset)
    return {
        "score": 100 * mean(unit(1 - v) for v in rates.values()) if len(rates) == 2 else None,
        "error_rates": rates,
        "missing_groups": [v for v in LANGUAGES if v not in rates],
    }
