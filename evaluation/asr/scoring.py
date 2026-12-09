"""Text-only ASR scoring, shared by the runtime and understanding pilot."""

from evaluation.asr import PROTOCOL
from evaluation.asr.overall_score import overall_score
from evaluation.text_errors import ERROR_FIELDS, LANGUAGES, TEXT_PROTOCOL, error_counts, language


def score_transcript(reference, hypothesis, lang):
    lang = language(lang)
    counts = error_counts(reference, hypothesis, lang)
    return {
        "protocol": PROTOCOL, "text_protocol": TEXT_PROTOCOL, "language": lang,
        **counts, "score": 100 * max(0.0, 1 - counts["error_rate"]),
    }


def score(case, answer, ctx=None):
    return score_transcript(case["reference"]["text"], answer, case["input"]["language"])


def aggregate(rows):
    groups = {lang: [] for lang in LANGUAGES}
    for row in rows:
        groups[language(row["language"])].append(row)
    by_language = {}
    for lang, group in groups.items():
        if not group:
            continue
        edits, units = sum(row["edits"] for row in group), sum(row["units"] for row in group)
        if units <= 0:
            raise ValueError("A language corpus must have nonempty reference transcripts")
        metric = "wer" if lang == "en" else "cer"
        counts = {"metric": metric, "cases": len(group), "edits": edits,
                  "units": units, "reference_units": units, "error_rate": edits / units,
                  metric: edits / units}
        # Old callers may only have total edits. Do not invent an S/D/I split.
        if all(all(key in row for key in ERROR_FIELDS) for row in group):
            counts.update({key: sum(row[key] for row in group) for key in ERROR_FIELDS})
        by_language[lang] = counts
    rates = {lang: counts["error_rate"] for lang, counts in by_language.items()}
    return {
        "protocol": PROTOCOL, "text_protocol": TEXT_PROTOCOL,
        "score": overall_score(english_wer=rates.get("en"), chinese_cer=rates.get("zh")),
        "by_language": by_language, "error_rates": rates,
        "missing_groups": [lang for lang in LANGUAGES if lang not in rates],
    }
