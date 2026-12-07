"""Objective SVS subscores for a voiced, score-conditioned singing request."""
from functools import lru_cache
import math
import unicodedata
import numpy as np
from evaluation.acoustics import STEP
from evaluation.metrics import edit_distance, language, scale
from utils.annotations import validate_notes
from utils.voice_parts import VOICE_GENDERS, check_gender, check_part

VOICE_GENDER_PROTOCOL = "svs-ce-singmos-rosvot-essentia-gender-v3"


@lru_cache(maxsize=1)
def chinese_converter():
    from opencc import OpenCC
    return OpenCC("t2s")


def lyric_characters(text, lang):
    text = unicodedata.normalize("NFKC", text).casefold()
    if language(lang) == "zh":
        text = chinese_converter().convert(text)
    return [char for char in text if char.isalnum()]


def lyric_errors(lyrics, transcript, lang):
    gold = lyric_characters(lyrics, lang)
    if not gold:
        raise ValueError("Empty normalized reference lyrics")
    edits = edit_distance(gold, lyric_characters(transcript, lang))
    return {"edits": edits, "reference_characters": len(gold), "cer": edits / len(gold)}


def pitch_accuracy(notes, candidate_hz):
    """Raw pitch accuracy on score-voiced frames, with missing and octave errors counted."""
    validate_notes(notes, offset=True)
    f0 = np.asarray(candidate_hz, dtype=float)
    if f0.ndim != 1 or not np.isfinite(f0).all() or (f0 < 0).any() or not notes:
        raise ValueError("Expected finite F0 values and a nonempty score")
    count = max(1, math.ceil(max(n['offset'] for n in notes) / STEP))
    times = np.arange(count, dtype=float) * STEP
    target = np.full(count, np.nan)
    for n in sorted(notes, key=lambda item: item['onset']):
        selected = (times >= n['onset']) & (times < n['offset'])
        target[selected] = n['pitch']
    reference = np.isfinite(target)
    if not reference.any():
        raise ValueError("No score-voiced frames")
    heard = np.zeros(count)
    n = min(count, len(f0))
    heard[:n] = f0[:n]
    candidates = reference & (heard > 0)
    error = np.abs(6900 + 1200*np.log2(heard[candidates]/440) - 100*target[candidates])
    hit, total = int((error <= 50 + 1e-8).sum()), int(reference.sum())
    return {"hits": hit, "reference_frames": total, "voiced_on_reference": int(candidates.sum()), "rpa": hit / total}


def quality_components(raw):
    return {"ce": 25 * scale(raw["ce"], 1, 10), "singmos": 25 * scale(raw["singmos"], 1, 5)}


def reduce_svs(quality, lyrics, pitch, target, predicted):
    binary = isinstance(target, str) and target in VOICE_GENDERS
    validate = check_gender if binary else check_part
    voice_key = "voice_gender" if binary else "voice_part"
    validate(target)
    if predicted is not None:
        validate(predicted)
    components = {
        **quality_components(quality),
        "lyric_cer": 20 * max(0, 1 - lyrics["cer"]),
        "raw_pitch_accuracy": 20 * pitch["rpa"],
        voice_key: 10.0 * (target == predicted),
    }
    q = math.fsum(components[k] for k in ("ce","singmos"))
    a = math.fsum(components[k] for k in ("lyric_cer","raw_pitch_accuracy",voice_key))
    return {"components": components, "quality_50": q, "adherence_50": a, "score": q+a}

def whisper_transcript(processor, model, wave, lang):
    import torch
    x = processor(wave, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
    with torch.inference_mode():
        ids = model.generate(**{k:v.to(model.device) for k,v in x.items()}, language=language(lang),
                             task="transcribe", do_sample=False, num_beams=1, max_new_tokens=128)
    return processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
