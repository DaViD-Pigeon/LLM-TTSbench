"""One acoustic measurement, or one hash-bound listening decision, per case."""

import hashlib
import json
import math
from functools import cached_property

import numpy as np

from evaluation.acoustics import RATE, STEP, boundaries, envelope
from evaluation.backends import ScorerUnavailable
from evaluation.metrics import finite
from evaluation.instruct_tts.voice import ECAPAVoice
from evaluation.tts.asr import tokens
from llm_ttsbench.audio import read_at_rate

ATTRIBUTES = ("gender", "rate", "loudness", "pitch", "reverb")
TIERS = {"full": 20, "partial": 10, "none": 0}
MEASURES = {
    "gender": {"voice_posterior"},
    "pitch": {"f0_hz", "pitch_delta_st"},
    "rate": {"syllables_per_s", "rate_ratio"},
    "loudness": {"lufs", "gain_db"},
    "reverb": set(),
}
RELATIVE = {"pitch_delta_st", "rate_ratio", "gain_db"}


class NeedsReview(Exception):
    """A measurement has insufficient evidence to assign an APS tier."""


def attribute(name):
    return "loudness" if name == "volume" else name


def bounds(value):
    low, high = value
    return (
        -math.inf if low is None else finite(low),
        math.inf if high is None else finite(high),
    )


def numeric_tier(value, full, partial):
    low, high = bounds(full)
    outer_low, outer_high = bounds(partial)
    if not outer_low <= low <= high <= outer_high:
        raise ValueError(
            "The full APS interval must be nested inside the partial interval"
        )
    value = finite(value)
    if low <= value <= high:
        return "full"
    return "partial" if outer_low <= value <= outer_high else "none"


def json_sha256(record):
    data = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def check_rule(control, expected_attribute=None):
    key = attribute(control["attribute"])
    if key not in ATTRIBUTES or (
        expected_attribute is not None and key != attribute(expected_attribute)
    ):
        raise ValueError("The APS rule must match the case's one declared attribute")
    if not isinstance(control["criterion"], str) or not control["criterion"].strip():
        raise ValueError("The APS rule requires a nonempty listening criterion")
    mode = control["metric"]
    if mode == "review":
        if key == "reverb" and control.get("target") not in {"dry", "wet"}:
            raise ValueError("Reverb review requires a dry or wet target")
        return control
    if mode not in MEASURES[key]:
        raise ValueError(f"{mode} does not measure {key}")
    if mode == "voice_posterior" and control.get("target") not in {"female", "male"}:
        raise ValueError("ECAPA requires a female or male target presentation")
    numeric_tier(0, control["full"], control["partial"])
    segments = control.get("segments")
    relative = mode in RELATIVE
    if relative and (
        not isinstance(segments, list)
        or len(segments) != 2
        or not all(isinstance(v, str) and v.strip() for v in segments)
    ):
        raise ValueError("Relative APS measurements require two ordered phrase anchors")
    if mode in {"syllables_per_s", "rate_ratio"}:
        counts = control["syllables"]
        if (
            not isinstance(counts, list)
            or len(counts) != (2 if relative else 1)
            or any(type(v) is not int or v <= 0 for v in counts)
        ):
            raise ValueError("Rate requires a positive syllable count per scored span")
    return control


def phrase_range(chunks, phrase, language):
    """Locate one complete occurrence in the blind ASR timestamps."""
    needle = tokens(phrase.replace("-", " "), language)
    stream, indices = [], []
    for index, chunk in enumerate(chunks):
        units = tokens(chunk["text"].replace("-", " "), language)
        stream.extend(units)
        indices.extend([index] * len(units))
    matches = [
        (indices[i], indices[i + len(needle) - 1])
        for i in range(len(stream) - len(needle) + 1)
        if needle and stream[i : i + len(needle)] == needle
    ]
    if len(matches) != 1:
        raise NeedsReview(f"Phrase must align uniquely: {phrase}")
    first, last = matches[0]
    start, end = chunks[first]["timestamp"][0], chunks[last]["timestamp"][1]
    if start is None or end is None or not 0 <= start < end:
        raise NeedsReview(f"Incomplete timestamps for phrase: {phrase}")
    return [start, end]


def active_rms(wave):
    try:
        rms, _ = envelope(wave)
    except ValueError as exc:
        raise NeedsReview("No measurable speech activity in selected span") from exc
    return rms, rms >= max(0.0001, float(rms.max()) * 0.07)


def speech_seconds(wave):
    _, active = active_rms(wave)
    frames = np.flatnonzero(active)
    start, stop = int(frames[0]), int(frames[-1]) + 1
    paused = sum(b - a for a, b in boundaries(~active[start:stop]) if b - a >= 15)
    return (stop - start - paused) * STEP


def rms_db(wave):
    rms, active = active_rms(wave)
    return float(20 * np.log10(np.sqrt(np.mean(np.square(rms[active])))))


class APSScorer:
    def __init__(self, audio, asr):
        self.audio = audio
        self.asr = asr

    @cached_property
    def rules(self):
        if "instruct_tts_controls" not in self.audio.config:
            return {}
        data = json.loads(self.audio.path("instruct_tts_controls").read_text())
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object keyed by InstructTTS case ID")
        return data

    @cached_property
    def reviews(self):
        if "instruct_tts_reviews" not in self.audio.config:
            return {}
        data = {}
        for line in self.audio.path("instruct_tts_reviews").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"], row["candidate_sha256"], row["control_sha256"]
            if (
                key in data
                or row["tier"] not in TIERS
                or not row.get("reason", "").strip()
            ):
                raise ValueError(f"Invalid or duplicate APS review: {row['id']}")
            data[key] = row
        return data

    @cached_property
    def voice(self):
        return ECAPAVoice(self.audio.path("instruct_ecapa"))

    @cached_property
    def f0(self):
        from swift_f0 import SwiftF0

        return SwiftF0(threads=2, spin=False)

    @cached_property
    def alignment(self):
        from transformers import pipeline

        processor, model = self.asr.whisper
        return pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device=model.device,
        )

    def rule_for(self, case):
        inline = case["reference"].get("control", {})
        rule = self.rules.get(case["id"], inline)
        if "metric" not in rule:
            raise ScorerUnavailable(f"Missing single-output APS rule for {case['id']}")
        return check_rule(rule, case["input"].get("attribute"))

    def estimate(self, control, wave, language):
        mode = control["metric"]
        if mode == "voice_posterior":
            active_rms(wave)
            probs = self.voice.probabilities(wave)
            return probs[control["target"]], {"posterior": probs}
        if mode == "lufs":
            from pyloudnorm import Meter

            if len(wave) < int(0.4 * RATE):
                raise NeedsReview("Clip too short for integrated LUFS")
            active_rms(wave)
            return float(Meter(RATE).integrated_loudness(wave)), {}

        spans = [[0.0, len(wave) / RATE]]
        if mode in RELATIVE:
            aligned = self.alignment(
                {"array": wave, "sampling_rate": RATE},
                return_timestamps="word",
                generate_kwargs={
                    "language": language,
                    "task": "transcribe",
                    "num_beams": 1,
                },
            )
            spans = [
                phrase_range(aligned["chunks"], phrase, language)
                for phrase in control["segments"]
            ]
            if spans[0][1] > spans[1][0] or spans[-1][1] > len(wave) / RATE + 0.03:
                raise NeedsReview("Phrase timestamps overlap or exceed the waveform")
        pieces = [wave[round(start * RATE) : round(end * RATE)] for start, end in spans]
        if mode in {"f0_hz", "pitch_delta_st"}:
            result = self.f0.detect(wave, RATE)
            voiced = (result.confidence >= 0.5) & (result.pitch_hz > 0)
            values = []
            for start, end in spans:
                selected = (
                    voiced & (result.timestamps >= start) & (result.timestamps < end)
                )
                if selected.sum() < 6:
                    raise NeedsReview("Too few voiced SwiftF0 frames in selected span")
                values.append(float(np.median(result.pitch_hz[selected])))
            measured = (
                12 * math.log2(values[1] / values[0]) if mode in RELATIVE else values[0]
            )
        elif mode in {"syllables_per_s", "rate_ratio"}:
            values = [
                n / speech_seconds(piece)
                for n, piece in zip(control["syllables"], pieces, strict=True)
            ]
            measured = values[1] / values[0] if mode in RELATIVE else values[0]
        else:
            values = [rms_db(piece) for piece in pieces]
            measured = values[1] - values[0]
        return measured, {"span_values": values, "spans_s": spans}

    def score(self, case, wav, language, audio_hash):
        rule = self.rule_for(case)
        digest = json_sha256(rule)
        review_key = case["id"], audio_hash, digest
        entry = {
            "metric": rule["metric"],
            "criterion": rule["criterion"],
            "control_sha256": digest,
            "candidate_sha256": audio_hash,
        }
        if rule.get("target") is not None:
            entry["target"] = rule["target"]
        if rule["metric"] != "review":
            entry.update(full=rule["full"], partial=rule["partial"])
        if review_key in self.reviews:
            review = self.reviews[review_key]
            return {
                **entry,
                "tier": review["tier"],
                "method": review.get("method", "review"),
                "reason": review["reason"],
                **{key: value for key, value in review.items()
                   if key.startswith("judge_") or key in {"heard", "evidence"}},
            }
        if rule["metric"] == "review":
            return {
                **entry,
                "tier": None,
                "method": "review",
                "reason": "Awaiting listening decision",
            }
        wave = np.asarray(read_at_rate(wav, RATE), dtype=np.float32)
        try:
            value, evidence = self.estimate(rule, wave, language)
        except NeedsReview as exc:
            return {**entry, "tier": None, "method": "review", "reason": str(exc)}
        if not math.isfinite(value):
            return {
                **entry,
                "tier": None,
                "method": "review",
                "reason": "Nonfinite acoustic measurement",
            }
        tier = numeric_tier(value, rule["full"], rule["partial"])
        return {
            **entry,
            "tier": tier,
            "method": "automatic",
            "value": value,
            **evidence,
        }
