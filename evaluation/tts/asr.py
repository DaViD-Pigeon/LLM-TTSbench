"""Language-specific ASR and text error rates following Seed-TTS-Eval model selection."""

import string
import unicodedata
from functools import cached_property

from evaluation.backends import ScorerUnavailable
from evaluation.metrics import edit_distance, language
from llm_ttsbench.audio import read_at_rate

WHISPER_MODEL = "openai/whisper-large-v3"
PARAFORMER_MODEL = "paraformer-zh"
RATE = 16000


def tokens(text, lang):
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


def text_error_rate(reference, hypothesis, lang):
    lang = language(lang)
    target, heard = tokens(reference, lang), tokens(hypothesis, lang)
    if not target:
        raise ValueError("TTS requires a nonempty target transcript")
    edits = edit_distance(target, heard)
    metric = "cer" if lang == "zh" else "wer"
    return {metric: edits / len(target), "edits": edits, "units": len(target)}


class SeedTTSASR:
    def __init__(self, audio):
        self.audio = audio
        self.device = audio.config.get("tts_asr_device", "cpu")

    @cached_property
    def whisper(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        local = "tts_whisper" in self.audio.config
        source = self.audio.path("tts_whisper") if local else WHISPER_MODEL
        try:
            processor = WhisperProcessor.from_pretrained(source, local_files_only=local)
            model = WhisperForConditionalGeneration.from_pretrained(source, local_files_only=local)
        except OSError as exc:
            raise ScorerUnavailable(f"Cannot load Whisper large-v3 from {source}: {exc}") from exc
        return processor, model.to(self.device).eval()

    @cached_property
    def paraformer(self):
        from funasr import AutoModel

        source = (
            str(self.audio.path("tts_paraformer"))
            if "tts_paraformer" in self.audio.config else PARAFORMER_MODEL
        )
        return AutoModel(model=source, device=self.device, disable_update=True)

    def transcript(self, wav, lang):
        import torch

        if lang == "zh":
            with torch.inference_mode():
                result = self.paraformer.generate(input=str(wav), batch_size_s=300)
            if not result or not isinstance(result[0], dict) or not isinstance(result[0].get("text"), str):
                raise ScorerUnavailable("Paraformer returned no transcription record")
            return result[0]["text"].strip()

        wave = read_at_rate(wav, RATE)
        processor, model = self.whisper
        long_form = len(wave) > processor.feature_extractor.n_samples
        fields = processor(
            wave, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True,
            truncation=not long_form, padding="longest" if long_form else "max_length",
        )
        with torch.inference_mode():
            ids = model.generate(
                fields.input_features.to(device=self.device, dtype=model.dtype),
                attention_mask=fields.attention_mask.to(self.device),
                language="en", task="transcribe", return_timestamps=long_form,
            )
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
