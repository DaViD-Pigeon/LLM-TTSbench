"""Raw CLAP, PAM and AnyAudio-Judge measurements for candidate audio."""
import math

import numpy as np
import soundfile as sf


class Clap:
    def __init__(self, checkpoint):
        from transformers import ClapModel, ClapProcessor

        self.processor = ClapProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = ClapModel.from_pretrained(checkpoint, local_files_only=True).eval()


class PAMQuality:
    def __init__(self, checkpoint):
        import torch
        from PAM import PAM

        self.model = PAM(model_fp=checkpoint, use_cuda=torch.cuda.is_available())

    def score(self, wav):
        import torch
        from torchaudio.functional import resample

        audio, rate = sf.read(wav, dtype="float32", always_2d=True)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Expected finite, nonempty audio for PAM")
        signal = resample(torch.from_numpy(audio.mean(axis=1)), rate, 44100)
        length = 7 * 44100
        if len(signal) < length:
            signal = signal.repeat((length + len(signal) - 1) // len(signal))[:length]
        split = len(signal) // length * length
        windows = signal[:split].reshape(-1, length)
        if split < len(signal):
            windows = torch.cat((windows, signal[-length:][None]))
        with torch.inference_mode():
            scores, _ = self.model.evaluate(windows, [0, len(windows)])
        value = float(scores[0])
        if not 0 <= value <= 1:
            raise ValueError("Invalid PAM score")
        return value


class ChecklistJudge:
    def __init__(self, checkpoint, *, dtype="bfloat16", device_map="auto"):
        import torch
        import transformers
        from anyaudio_judge import AnyAudioJudge

        precision = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
        options = dict(local_files_only=True, trust_remote_code=False)
        config = transformers.AutoConfig.from_pretrained(checkpoint, **options)
        processor = transformers.AutoProcessor.from_pretrained(checkpoint, **options)
        model_class = getattr(transformers, config.architectures[0])
        model, info = model_class.from_pretrained(
            checkpoint, torch_dtype=precision, device_map=device_map, output_loading_info=True, **options,
        )
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete AnyAudio-Judge checkpoint: {info}")
        # The MusicGen FP32 run also converted nested Omni towers after loading.
        if dtype == "float32" and any(p.is_floating_point() and p.dtype != precision for p in model.parameters()):
            model.to(dtype=precision)
        model.eval()

        class Judge(AnyAudioJudge):
            def _build_inputs(self, system, user_text, audio):
                inputs = super()._build_inputs(system, user_text, audio)
                return {k: v.to(dtype=self.torch_dtype) if isinstance(v, torch.Tensor)
                        and v.is_floating_point() else v for k, v in inputs.items()}

        self.model = Judge(getattr(model, "thinker", model), processor, torch_dtype=precision)

    def probabilities(self, wav, questions):
        """Return one raw yes probability per question, in the caller's order."""
        if not questions or any(not isinstance(q.get("question"), str) or not q["question"].strip()
                                for q in questions):
            raise ValueError("Expected nonempty checklist questions")
        answer = self.model.judge(str(wav), questions, mode="logits")
        if answer.mode != "logits" or len(answer.items) != len(questions):
            raise ValueError("Incomplete AnyAudio-Judge verdict")
        values = []
        for index, (question, item) in enumerate(zip(questions, answer.items, strict=True)):
            if item.id != index or item.question != question["question"]:
                raise ValueError("AnyAudio-Judge returned a different question")
            if item.p_yes is None or not math.isfinite(item.p_yes) or not 0 <= item.p_yes <= 1:
                raise ValueError("Invalid AnyAudio-Judge probability")
            values.append(float(item.p_yes))
        return values
