"""Lazy, waveform-only scorers. Model weights and calibration files are scoring-side configuration."""

import hashlib
import json
from functools import cached_property
from pathlib import Path

import numpy as np

from evaluation.acoustics import RATE, InstrumentTranscriber, envelope, pitch_track
from evaluation.metrics import language, scale, unit
from llm_ttsbench.audio import read_at_rate


class ScorerUnavailable(RuntimeError):
    """A scoring dependency is missing; the archived model answer can be scored later."""


class AudioScorers:
    def __init__(self, config=None, *, base="."):
        self.config = config or {}
        self.base = Path(base)

    def path(self, name):
        if name not in self.config:
            raise ScorerUnavailable(f"Scorer configuration requires {name}")
        path = self.base / self.config[name]
        if not path.exists():
            raise ScorerUnavailable(f"Missing {name}: {path}")
        return path

    @cached_property
    def whisper(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        root = self.path("whisper")
        return (
            WhisperProcessor.from_pretrained(root, local_files_only=True),
            WhisperForConditionalGeneration.from_pretrained(root, local_files_only=True).eval(),
        )

    def transcript(self, path, lang):
        import torch

        processor, model = self.whisper
        fields = processor(
            read_at_rate(path, RATE),
            sampling_rate=RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            ids = model.generate(
                **fields, language=language(lang), task="transcribe", max_new_tokens=256
            )
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @cached_property
    def squim(self):
        import torchaudio

        return torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval()

    def quality(self, path):
        import torch
        from torchmetrics.functional.audio.dnsmos import (
            deep_noise_suppression_mean_opinion_score,
        )

        wave = torch.as_tensor(read_at_rate(path, RATE), dtype=torch.float32)
        with torch.inference_mode():
            scores = deep_noise_suppression_mean_opinion_score(
                wave, RATE, personalized=False, num_threads=2
            )
            _, predicted_pesq, _ = self.squim(wave[None, :])
        return {
            "dnsmos_ovrl": float(scores.reshape(-1, 4)[0, 3]),
            "squim_pesq": float(predicted_pesq.item()),
        }

    @cached_property
    def calibration(self):
        return json.loads(self.path("calibration").read_text(encoding="utf-8"))["anchors"]

    def normalized_quality(self, raw, lang):
        anchors = self.calibration[language(lang)]
        return {k: scale(v, anchors[k]["low"], anchors[k]["high"]) for k, v in raw.items()}

    @cached_property
    def basic_tts(self):
        from evaluation.tts.scoring import TTSScorer

        return TTSScorer(self)

    @cached_property
    def music(self):
        from evaluation.music_scoring import MusicScorer

        return MusicScorer(self)

    @cached_property
    def muq(self):
        from evaluation.muq import MuQSimilarity

        return MuQSimilarity(self.path("muq_checkpoint"), self.config.get("muq_device"))

    @cached_property
    def pam(self):
        from evaluation.audio_judge import PAMQuality

        return PAMQuality(self.path("pam_checkpoint"))

    @cached_property
    def audio_judge(self):
        from evaluation.audio_judge import ChecklistJudge

        return ChecklistJudge(self.path("tta_judge_checkpoint"),
                              dtype=self.config.get("judge_dtype", "bfloat16"),
                              device_map=self.config.get("judge_device_map", "auto"))

    @cached_property
    def sound_clap(self):
        from evaluation.audio_judge import Clap

        return Clap(self.path("clap"))

    @cached_property
    def music_clap(self):
        from evaluation.audio_judge import Clap

        return Clap(self.path("music_clap")) if "music_clap" in self.config else self.sound_clap

    def clap(self, path, description, *, music=False):
        # The archived helper scores a 10 s window. Use the whole clip including its last window.
        import torch

        scorer = self.music_clap if music else self.sound_clap
        sr = 48000
        wave = read_at_rate(path, sr)
        scores, weights = [], []
        size = 10 * sr
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError("Expected finite, nonempty audio for CLAP")
        text = scorer.processor.tokenizer([description], padding=True, return_tensors="pt")
        for start in range(0, len(wave), size):
            chunk = wave[start : start + size]
            features = scorer.processor.feature_extractor(
                [np.pad(chunk, (0, size - len(chunk)))], sampling_rate=sr, return_tensors="pt",
            )
            with torch.inference_mode():
                features = scorer.model(**features, **text)
                cosine = torch.nn.functional.cosine_similarity(
                    features.audio_embeds, features.text_embeds
                ).item()
            scores.append(cosine)
            weights.append(len(chunk))
        return float(np.average(scores, weights=weights))

    @cached_property
    def aesthetic_predictor(self):
        from audiobox_aesthetics.infer import initialize_predictor

        if "aesthetics_checkpoint" not in self.config:
            return initialize_predictor()
        checkpoint = self.path("aesthetics_checkpoint")
        if checkpoint.is_dir() or checkpoint.suffix == ".safetensors":
            import torch
            from audiobox_aesthetics.infer import AXES_NAME, AesMultiOutput, AesPredictor, Normalize
            snapshot = checkpoint if checkpoint.is_dir() else checkpoint.parent
            if not (snapshot / "config.json").is_file() or not (snapshot / "model.safetensors").is_file():
                raise ScorerUnavailable(f"Expected an AudioBox Hugging Face snapshot in {snapshot}")
            if checkpoint.is_file() and not checkpoint.samefile(snapshot / "model.safetensors"):
                raise ValueError("Configured AudioBox file does not match the snapshot weights")

            class LocalSnapshotPredictor(AesPredictor):
                def setup_model(self):
                    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
                    self.device = torch.device(device)
                    self.model = AesMultiOutput.from_pretrained(str(snapshot), local_files_only=True).to(self.device).eval()
                    self.target_transform = {axis: Normalize(**self.model.target_transform[axis]) for axis in AXES_NAME}

            return LocalSnapshotPredictor(str(snapshot))
        return initialize_predictor(ckpt=str(checkpoint))

    def aesthetic(self, path):
        import torch

        wave = torch.as_tensor(read_at_rate(path, RATE), dtype=torch.float32)[None, :]
        row = self.aesthetic_predictor.forward([{"path": wave, "sample_rate": RATE}])[0]
        ce, pq = float(row["CE"]), float(row["PQ"])
        return {"ce": ce, "pq": pq, "aesthetic": (scale(ce, 1, 10) + scale(pq, 1, 10)) / 2}

    @cached_property
    def svs_rosvot(self):
        from evaluation.rosvot import RosvotNotes

        root = (self.path("svs_rosvot_repo") if "svs_rosvot_repo" in self.config
                else Path(__file__).resolve().parents[1] / "weights" / "rosvot")
        interpreter = root.parent / "rosvot-env" / "bin" / "python"
        if "svs_rosvot_python" in self.config:
            interpreter = self.path("svs_rosvot_python")
        return RosvotNotes(root, interpreter if interpreter.is_file() else None)

    @cached_property
    def svs_voice_gender(self):
        from evaluation.singing_gender import SingingGender

        folder = (self.path("svs_gender_essentia") if "svs_gender_essentia" in self.config
                  else Path(__file__).resolve().parents[1] / "weights" / "essentia-gender")
        return SingingGender(folder)

    @cached_property
    def svs_mos_model(self):
        from evaluation.singing_quality import load_model

        return load_model(self.path("svs_singmos_repo"), self.path("svs_singmos_weights"),
                          self.path("svs_singmos_cache"))

    def svs_transcript(self, wave, lang):
        from evaluation.singing import whisper_transcript
        processor, model = self.whisper
        return whisper_transcript(processor, model, wave, lang)

    def singmos(self, wave):
        import torch
        with torch.inference_mode():
            audio = torch.from_numpy(np.asarray(wave, dtype=np.float32))[None]
            return float(self.svs_mos_model(audio, torch.tensor([audio.shape[-1]])).item())

    @cached_property
    def instrument_dictionary(self):
        return InstrumentTranscriber(self.path("instrument_library"))

    def instruments(self, path):
        if "instrument_predictions" not in self.config:
            return self.instrument_dictionary(path)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        record = json.loads((self.path("instrument_predictions") / f"{digest}.json").read_text())
        if (
            record["audio_sha256"] != digest
            or record["backend"] != self.config["instrument_backend"]
        ):
            raise ValueError("External note transcription has a mismatched WAV or backend")
        from evaluation.yourmt3_worker import NOTE_FORMAT

        if record.get("note_format") == NOTE_FORMAT:
            from evaluation.instrument_scoring import decode_programs

            return decode_programs(record["notes"])
        return record["notes"]

    def complex_instruction(self, path, instruction):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        prompt_hash = hashlib.sha256(instruction.encode()).hexdigest()
        key = f"{digest}-{prompt_hash}.json"
        record = json.loads((self.path("instruction_judgments") / key).read_text())
        if (
            record["audio_sha256"] != digest
            or record["instruction_sha256"] != prompt_hash
            or record["backend"] != self.config["instruction_backend"]
        ):
            raise ValueError("Mismatched InstructTTSEval judgment")
        value = record["adherence"]
        if value not in {0, 1}:
            raise ValueError("The archived judge decision must be binary")
        return float(value)

    @cached_property
    def voice_classifier(self):
        from transformers import pipeline

        return pipeline(
            "audio-classification", model=str(self.path("voice_presentation_model")), device=-1
        )

    def control_value(self, path, spec):
        attr = spec["attribute"]
        wave = read_at_rate(path, RATE)
        if attr == "gender":
            results = self.voice_classifier({"array": wave, "sampling_rate": RATE}, top_k=None)
            mapping = self.config.get("voice_label_map", {})
            votes = {
                mapping.get(r["label"], r["label"]).casefold(): float(r["score"]) for r in results
            }
            target = spec["target"].casefold()
            if target not in votes:
                raise ValueError(f"Set voice_label_map for target {target}")
            return votes[target]
        if attr == "pitch":
            values = pitch_track(wave)
            return float(np.median(values[values > 0])) if np.any(values > 0) else None
        if attr == "loudness":
            import pyloudnorm

            value = pyloudnorm.Meter(RATE).integrated_loudness(wave)
            return float(value) if np.isfinite(value) else None
        try:
            rms, active = envelope(wave)
        except ValueError:
            return None
        if attr == "rate":
            return float(spec["syllables"]) / active
        if attr == "reverb":
            last = np.flatnonzero(rms >= 0.5 * rms.max())[-1]
            tail = np.pad(rms, (0, 16))[last + 4 : last + 16]
            return float(20 * np.log10(max(1e-8, np.sqrt(np.mean(tail**2)) / rms.max())))
        raise ValueError(f"Unknown control attribute {attr}")

    def instruction(self, path, spec, paired_path=None):
        value = self.control_value(path, spec)
        if value is None:
            return 0.0
        if spec["attribute"] == "gender":
            return unit(value)
        if "range" in spec:
            low, high = spec["range"]
            if low is not None and high is not None and low > high:
                raise ValueError("Invalid control target range")
            return float((low is None or value >= low) and (high is None or value <= high))
        if paired_path is None or spec.get("direction") not in {"higher", "lower"}:
            raise ValueError("Supply an absolute range or a higher/lower paired control")
        other = self.control_value(paired_path, spec)
        if other is None:
            return 0.0
        high, low = (value, other) if spec["direction"] == "higher" else (other, value)
        attr = spec["attribute"]
        if attr == "pitch":
            return float(high >= low * 2 ** (2 / 12))
        if attr == "rate":
            return float(high >= low * 1.2)
        return float(high - low >= (3 if attr == "loudness" else 4))
