"""Language normalization, edit counts, calibrated unit scores, and stratified means."""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from llm_ttsbench.chat import model_text

from .tts import PROTOCOL_V2

LANGUAGES = ("en", "zh")


def language(name):
    key = str(name).casefold()
    aliases = {
        "en": "en",
        "english": "en",
        "zh": "zh",
        "chinese": "zh",
        "mandarin": "zh",
        "中文": "zh",
    }
    if key not in aliases:
        raise ValueError(f"Expected zh or en, got {name}")
    return aliases[key]


@lru_cache(maxsize=1)
def english_normalizer():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    return EnglishTextNormalizer({})


def tokenized(text, lang):
    text = unicodedata.normalize("NFKC", model_text(text)).casefold().replace("’", "'")
    text = re.sub(r"\[(inaudible|unclear)\]", " ", text)
    if text.strip() == "unknown":
        return []
    if language(lang) == "zh":
        return [c for c in text if c.isalnum()]
    return english_normalizer()(text).split()


def edit_counts(target, prediction, lang):
    gold, hyp = tokenized(target, lang), tokenized(prediction, lang)
    if not gold:
        raise ValueError("A nonempty reference transcript is required")
    return edit_distance(gold, hyp), len(gold)


def edit_distance(gold, hyp):
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(gold, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite metric")
    return number


def unit(value):
    return min(1.0, max(0.0, finite(value)))


def scale(value, low, high):
    low, high = finite(low), finite(high)
    if high <= low:
        raise ValueError("Calibration high must exceed low")
    return unit((finite(value) - low) / (high - low))


def mean(values):
    values = list(values)
    if not values:
        raise ValueError("Empty metric group")
    return sum(values) / len(values)


def macro(rows, key, groups, *, value="score"):
    by_group = {g: [] for g in groups}
    for r in rows:
        if r[key] not in by_group:
            raise ValueError(f"Unknown {key}: {r[key]}")
        by_group[r[key]].append(r[value])
    scores = {k: mean(v) for k, v in by_group.items() if v}
    return {
        "score": mean(scores.values()) if len(scores) == len(by_group) else None,
        "groups": scores,
        "missing_groups": [k for k in by_group if k not in scores],
    }


def short_answer(text):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(w for w in words if w not in {"a", "an", "the"})


def majority_answer(reference):
    answers = reference.get("answers")
    if answers is None:
        answers = [reference["answer"]]
    if not isinstance(answers, list) or not answers:
        raise ValueError("Reference answers must be a nonempty list")
    counts = Counter(short_answer(a) for a in answers).most_common()
    if not counts[0][0] or counts[0][1] <= len(answers) / 2:
        raise ValueError("No majority reference answer")
    return counts[0][0]


def component_means(task, rows):
    """Keep diagnostic units and measured counts separate from the stratified task score."""
    columns = {
        "tts": ("C", "D", "P", "dnsmos_ovrl", "squim_pesq"),
        "instruct_tts": ("C", "D", "P", "adherence", "dnsmos_ovrl", "squim_pesq"),
        "tta": ("clap_cosine", "aesthetic", "ce", "pq"),
        "text_to_music": ("clap_cosine", "aesthetic", "ce", "pq"),
        "score_to_instrument": ("instrument_note.f1", "pitch_onset.f1", "aesthetic", "ce", "pq"),
        "svs": ("quality_50", "adherence_50", "lyric_cer", "raw_pitch_accuracy", "components.voice_gender", "components.voice_part", "ce", "singmos", "note.f1", "ffe", "aesthetic", "pq"),
        "sed": ("f1",),
        "music_transcription": ("f1",),
    }
    summary = {}
    keys = columns.get(task, ())
    if task == "tts" and any(row.get("protocol") == PROTOCOL_V2 for row in rows):
        keys = ("C", "accuracy_score")
        for metric in ("dnsmos_bak", "nisqa_mos", "utmosv2"):
            keys += (metric, f"{metric}_score")
    elif task == "tts" and any("overall_score" in row for row in rows):
        keys += ("accuracy_score", "dnsmos_score", "squim_pesq_score")
    elif task == "instruct_tts" and any("deear_score" in row for row in rows):
        keys = ("accuracy_score", "adherence_score", "deear_score", "score_arousal",
                "score_prosody", "score_nature", "score_expressive")
        for metric in ("dnsmos_bak", "nisqa_mos", "utmosv2"):
            keys += (metric, f"{metric}_score")
    if task == "text_to_music" and any("muq_cosine" in row for row in rows):
        keys = ("muq_cosine", "quality_50", "adherence_50", "checklist_30", "ce", "pq",
                "components.muq", "components.no_vocal", "components.instruments", "components.style")
    for key in keys:
        values = []
        for row in rows:
            value = row
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value is not None:
                values.append(value)
        summary[key] = {"mean": mean(values) if values else None, "n": len(values)}
    if task in {"tts", "instruct_tts", "asr"}:
        for lang, metric in (("en", "wer"), ("zh", "cer")):
            measured = [r for r in rows if r["language"] == lang and "units" in r]
            units = sum(r["units"] for r in measured)
            summary[metric] = {
                "corpus_rate": sum(r["edits"] for r in measured) / units if units else None,
                "n": len(measured),
                "reference_units": units,
            }
    return summary
