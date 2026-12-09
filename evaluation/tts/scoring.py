"""Score Basic TTS from the archived candidate WAV and the target text."""

from functools import cached_property

from evaluation.metrics import LANGUAGES, language, macro
from evaluation.tts import PROTOCOL_V1, PROTOCOL_V2, resolve_protocol
from evaluation.tts.asr import SeedTTSASR
from evaluation.text_errors import text_error_rate
from evaluation.tts.overall_score import overall_quality_score, overall_score
from evaluation.tts.quality import make_quality_scorer


class TTSScorer:
    def __init__(self, audio, *, protocol=None):
        self.audio = audio
        self.asr = SeedTTSASR(audio)
        self.protocol = resolve_protocol(protocol or audio.config.get("tts_protocol", PROTOCOL_V2))
        if self.protocol not in (PROTOCOL_V1, PROTOCOL_V2):
            raise ValueError(f"Unsupported Seed-TTS ASR protocol: {self.protocol}")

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

    def score(self, case, wav):
        fields = case["input"]
        lang = language(fields["language"])
        group = {"protocol": self.protocol, "language": lang}
        if wav is None:
            return {**group, "score": 0.0, "overall_score": 0.0}
        transcript = self.asr.transcript(wav, lang)
        counts = text_error_rate(fields["text"], transcript, lang)
        error = counts["cer" if lang == "zh" else "wer"]
        raw = self.measure(wav)
        if self.protocol == PROTOCOL_V2:
            points = overall_quality_score(error_rate=error, measured=raw)
        else:
            points = overall_score(
                error_rate=error, dnsmos=raw["dnsmos_ovrl"], squim_pesq=raw["squim_pesq"],
            )
            points["D"] = points["dnsmos_score"] / 30
            points["P"] = points["squim_pesq_score"] / 20
        return {
            **group, "transcript": transcript, "error_rate": error, **counts, **raw,
            "C": points["accuracy_score"] / 50, **points, "score": points["overall_score"],
        }


def score(case, wav, ctx):
    return ctx.audio.basic_tts.score(case, wav)


def aggregate(rows):
    protocol = rows[0]["protocol"] if rows else PROTOCOL_V2
    return {"protocol": protocol, **macro(rows, "language", LANGUAGES)}
