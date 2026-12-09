"""Audio-independent speech WER/CER; preserves Basic TTS normalization.

Response parsing belongs to the caller. Pass only reference/hypothesis text.
"""

import string
import unicodedata

TEXT_PROTOCOL = "speech-text-v1"
LANGUAGES = ("en", "zh")
ERROR_FIELDS = ("substitutions", "deletions", "insertions")


def language(name):
    aliases = {
        "en": "en", "english": "en", "zh": "zh", "chinese": "zh",
        "mandarin": "zh", "mandarin chinese": "zh", "中文": "zh",
    }
    try:
        return aliases[str(name).strip().casefold()]
    except KeyError as exc:
        raise ValueError(f"Expected zh or en, got {name}") from exc


def tokens(text, lang):
    lang = language(lang)
    if not isinstance(text, str):
        raise TypeError("A transcript must be a string")
    text = unicodedata.normalize("NFKC", text).replace("’", "'").lower()
    if lang == "zh":
        from zhconv import convert

        text = convert(text, "zh-cn")
    cleaned = "".join(
        ch for ch in text
        if (ch == "'" and lang == "en")
        or (ch not in string.punctuation and not unicodedata.category(ch).startswith("P"))
    )
    words = cleaned.split()
    return list("".join(words)) if lang == "zh" else words


def alignment_counts(reference, hypothesis):
    """Levenshtein S/D/I; resolve ties as substitution, deletion, insertion."""
    previous = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, start=1):
        current = [(0, i, 0)]
        for j, hyp in enumerate(hypothesis, start=1):
            sub, delete, insert = previous[j - 1]
            if ref == hyp:
                current.append((sub, delete, insert))
                continue
            d_sub, d_del, d_ins = previous[j]
            i_sub, i_del, i_ins = current[j - 1]
            current.append(min(
                (sub + 1, delete, insert), (d_sub, d_del + 1, d_ins), (i_sub, i_del, i_ins + 1),
                key=sum,
            ))
        previous = current
    return dict(zip(ERROR_FIELDS, previous[-1]))


def edit_distance(reference, hypothesis):
    return sum(alignment_counts(reference, hypothesis).values())


def error_counts(reference, hypothesis, lang):
    """Return raw S/D/I/N and WER (en) or CER (zh), without clipping."""
    lang = language(lang)
    target, heard = tokens(reference, lang), tokens(hypothesis, lang)
    if not target:
        raise ValueError("A nonempty reference transcript is required after normalization")
    counts = alignment_counts(target, heard)
    edits, units = sum(counts.values()), len(target)
    metric = "wer" if lang == "en" else "cer"
    return {
        **counts, "edits": edits, "units": units, "reference_units": units,
        "metric": metric, "error_rate": edits / units, metric: edits / units,
    }


def text_error_rate(reference, hypothesis, lang):
    """Keep the historical TTS result shape for existing scoring consumers."""
    counts = error_counts(reference, hypothesis, lang)
    metric = counts["metric"]
    return {metric: counts[metric], "edits": counts["edits"], "units": counts["units"]}
