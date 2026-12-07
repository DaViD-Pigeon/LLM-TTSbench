"""Score basic TTS on the archived candidate WAV and its matched reference."""

import hashlib
import json
import tempfile
from functools import cached_property
from pathlib import Path

from evaluation.backends import ScorerUnavailable
from evaluation.metrics import LANGUAGES, language, macro
from evaluation.tts.asr import SeedTTSASR, text_error_rate
from evaluation.tts.overall_score import overall_score

PROTOCOL = "tts-gt-50-30-20-v1"


class TTSScorer:
    def __init__(self, audio):
        self.audio = audio
        self.asr = SeedTTSASR(audio)

    @cached_property
    def baseline(self):
        path = self.audio.path("tts_gt_baseline")
        rows = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["task"] != "tts":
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

        if "tts_gt_baseline" in self.audio.config:
            record = self.baseline.get(ident)
            if record is None:
                raise ScorerUnavailable(f"Missing archived GT scores for {ident}")
            if record["gt_sha256"] != digest:
                raise ValueError(f"Archived GT scores do not match reference audio: {ident}")
            return record["raw"], {
                "gt_sha256": digest, "gt_projected_sha256": record.get("projected_sha256"),
                "gt_baseline_run": record.get("run"),
            }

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
            return {"language": lang, "score": 0.0, "overall_score": 0.0}

        gt, provenance = self.gt_quality(case, base)
        transcript = self.asr.transcript(wav, lang)
        counts = text_error_rate(fields["text"], transcript, lang)
        error = counts["cer" if lang == "zh" else "wer"]
        raw = self.audio.quality(wav)
        points = overall_score(
            error_rate=error,
            dnsmos=raw["dnsmos_ovrl"], gt_dnsmos=gt["dnsmos_ovrl"],
            squim_pesq=raw["squim_pesq"], gt_squim_pesq=gt["squim_pesq"],
        )
        return {
            "language": lang, "transcript": transcript, "error_rate": error,
            **counts, **raw, **provenance,
            "gt_dnsmos_ovrl": gt["dnsmos_ovrl"], "gt_squim_pesq": gt["squim_pesq"],
            "C": points["accuracy_score"] / 50, "D": points["dnsmos_score"] / 30,
            "P": points["squim_pesq_score"] / 20,
            **points, "score": points["overall_score"],
        }


def score(case, wav, ctx):
    return ctx.audio.basic_tts.score(case, wav, ctx.base)


def aggregate(rows):
    return {"protocol": PROTOCOL, **macro(rows, "language", LANGUAGES)}
