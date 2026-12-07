"""Score basic TTS on the archived candidate WAV and its matched reference."""

import hashlib
import json
import tempfile
from functools import cached_property
from pathlib import Path

from evaluation.backends import ScorerUnavailable
from evaluation.metrics import LANGUAGES, language, macro
from evaluation.tts import PROTOCOL_V1, PROTOCOL_V2
from evaluation.tts.asr import SeedTTSASR, text_error_rate
from evaluation.tts.overall_score import QUALITY_WEIGHTS, overall_quality_score, overall_score
from evaluation.tts.quality import make_quality_scorer

PROTOCOL = PROTOCOL_V1


class TTSScorer:
    def __init__(self, audio, *, protocol=None, task="tts", baseline_key="tts_gt_baseline"):
        self.audio = audio
        self.asr = SeedTTSASR(audio)
        self.protocol = protocol or audio.config.get("tts_protocol", PROTOCOL_V1)
        self.task = task
        self.baseline_key = baseline_key
        if self.protocol not in (PROTOCOL_V1, PROTOCOL_V2):
            raise ValueError(f"Unknown basic TTS protocol: {self.protocol}")

    @cached_property
    def measure(self):
        if self.protocol == PROTOCOL_V1:
            return self.audio.quality
        return make_quality_scorer(
            self.audio.path("tts_dnsmos_dir"),
            self.audio.path("tts_nisqa_dir"),
            self.audio.path("tts_utmos_checkpoint"),
            device=self.audio.config.get("tts_quality_device", "cpu"),
        )

    @cached_property
    def baseline(self):
        path = self.audio.path(self.baseline_key)
        rows = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["task"] != self.task:
                continue
            ident = row["id"]
            if ident in rows:
                raise ValueError(f"Duplicate basic TTS GT baseline: {ident}")
            rows[ident] = row
        return rows

    def gt_quality(self, case, base):
        ident = case["id"]
        source = Path(base) / case["reference"]["audio"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        expected = case.get("audio", {}).get("sha256")
        if expected is not None and expected != digest:
            raise ValueError(f"Reference audio checksum mismatch: {ident}")

        if self.baseline_key in self.audio.config:
            record = self.baseline.get(ident)
            if record is None:
                raise ScorerUnavailable(f"Missing archived GT scores for {ident}")
            if record["gt_sha256"] != digest:
                raise ValueError(f"Archived GT scores do not match reference audio: {ident}")
            if self.protocol == PROTOCOL_V2 and (
                record.get("projected_sha256") or not QUALITY_WEIGHTS.keys() <= record["raw"].keys()
            ):
                raise ValueError(f"V2 requires three scores measured on original GT audio: {ident}")
            return record["raw"], {
                "gt_sha256": digest, "gt_projected_sha256": record.get("projected_sha256"),
                "gt_baseline_run": record.get("run"),
            }

        if self.protocol == PROTOCOL_V2:
            return self.measure(source), {"gt_sha256": digest}

        import soundfile as sf

        from utils.render import griffin_lim
        from utils.spectrogram import GRID, Spectrum

        with tempfile.TemporaryDirectory(prefix="tts-gt-") as work:
            projected = Path(work) / "gt.wav"
            wave = griffin_lim(Spectrum.from_audio(source).db())
            sf.write(projected, wave, GRID.rate, subtype="PCM_16")
            raw = self.audio.quality(projected)
            return raw, {
                "gt_sha256": digest,
                "gt_projected_sha256": hashlib.sha256(projected.read_bytes()).hexdigest(),
            }

    def score(self, case, wav, base):
        fields = case["input"]
        lang = language(fields["language"])
        if wav is None:
            return {"protocol": self.protocol, "language": lang, "score": 0.0, "overall_score": 0.0}

        gt, provenance = self.gt_quality(case, base)
        transcript = self.asr.transcript(wav, lang)
        counts = text_error_rate(fields["text"], transcript, lang)
        error = counts["cer" if lang == "zh" else "wer"]
        raw = self.measure(wav)
        if self.protocol == PROTOCOL_V2:
            points = overall_quality_score(error_rate=error, measured=raw, gt=gt)
            reference_scores = {f"gt_{metric}": gt[metric] for metric in QUALITY_WEIGHTS}
        else:
            points = overall_score(
                error_rate=error,
                dnsmos=raw["dnsmos_ovrl"], gt_dnsmos=gt["dnsmos_ovrl"],
                squim_pesq=raw["squim_pesq"], gt_squim_pesq=gt["squim_pesq"],
            )
            reference_scores = {
                "gt_dnsmos_ovrl": gt["dnsmos_ovrl"], "gt_squim_pesq": gt["squim_pesq"],
                "D": points["dnsmos_score"] / 30, "P": points["squim_pesq_score"] / 20,
            }
        return {
            "protocol": self.protocol, "language": lang, "transcript": transcript, "error_rate": error,
            **counts, **raw, **provenance, **reference_scores,
            "C": points["accuracy_score"] / 50,
            **points, "score": points["overall_score"],
        }


def score(case, wav, ctx):
    return ctx.audio.basic_tts.score(case, wav, ctx.base)


def aggregate(rows):
    protocol = rows[0].get("protocol", PROTOCOL_V1) if rows else PROTOCOL_V1
    return {"protocol": protocol, **macro(rows, "language", LANGUAGES)}
