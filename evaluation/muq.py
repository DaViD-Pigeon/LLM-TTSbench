"""Offline MuQ-MuLan music/text cosine, using the joint large checkpoint."""
import hashlib
import json
from pathlib import Path

import numpy as np

from llm_ttsbench.audio import read_at_rate

CHECKPOINT_SHA256 = "d42ae3f7cb9b66759ee0089ddc70e2f28b130c2d8ba621457358272d32dd0444"


class MuQSimilarity:
    def __init__(self, checkpoint, device=None):
        import torch
        from muq import MuQ, MuQMuLan
        from muq.muq_mulan.models.audio import AudioSpectrogramTransformerPretrained
        from muq.muq_mulan.models.mulan import MuLanModel
        from muq.muq_mulan.models.text import TextTransformerPretrained
        from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

        root = Path(checkpoint)
        weights = root / "pytorch_model.bin"
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Unexpected MuQ-MuLan-large checkpoint")
        audio_root = root.parent / "MuQ-large-msd-iter"
        text_root = root.parent / "xlm-roberta-base"

        # The joint checkpoint contains both towers. Construct them from their
        # local configs before loading the joint weights to avoid a second download.
        class AudioTower(AudioSpectrogramTransformerPretrained):
            def _init_pretrained_model(self, model_name):
                if model_name != "OpenMuQ/MuQ-large-msd-iter":
                    raise ValueError(f"Unexpected MuQ audio tower {model_name}")
                self.model = MuQ(json.loads((audio_root / "config.json").read_text()))

        class TextTower(TextTransformerPretrained):
            def _init_pretrained_model(self):
                if self.model_name != "xlm-roberta-base":
                    raise ValueError(f"Unexpected MuQ text tower {self.model_name}")
                return XLMRobertaModel(XLMRobertaConfig.from_pretrained(text_root, local_files_only=True))

        class LocalMuQ(MuQMuLan):
            @classmethod
            def create_MuLan_from_config(cls, config, hf_hub_cache_dir=None):
                audio = AudioTower(model_name=config.audio_model.name, model_dim=config.audio_model.model_dim,
                                   use_layer_idx=config.audio_model.use_layer_idx, frozen_pretrained=False,
                                   **config.audio_transformer)
                text = TextTower(model_name=config.text_model.name, model_dim=config.text_model.model_dim,
                                 frozen_pretrained=False, **config.text_transformer)
                return MuLanModel(audio_transformer=audio, text_transformer=text, **config.mulan)

        model = LocalMuQ(config=json.loads((root / "config.json").read_text()))
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True), strict=True)
        model.mulan.text._tokenizer = AutoTokenizer.from_pretrained(text_root, local_files_only=True)
        self.model = model.float().to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()

    def cosine(self, wav, caption):
        import torch

        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("Expected a music description")
        wave = read_at_rate(wav, 24000)
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError("Expected finite, nonempty music audio")
        # Correct the rounding of the benchmark's ten-second clips after resampling.
        if abs(len(wave) - 240000) <= 2:
            wave = np.pad(wave[:240000], (0, max(0, 240000 - len(wave))))
        with torch.inference_mode():
            audio = self.model(wavs=torch.from_numpy(wave).float()[None].to(self.model.device))
            text = self.model(texts=[caption])
            value = self.model.calc_similarity(audio, text).item()
        if not -1.00001 <= value <= 1.00001:
            raise ValueError("Invalid MuQ-MuLan cosine")
        return value
