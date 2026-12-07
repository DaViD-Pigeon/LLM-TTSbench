"""Fixed two-class ECAPA-TDNN voice presentation inference."""

import importlib.util
from pathlib import Path

from .deear import sha256

ASSETS = {
    "model.py": "fb9f21d3cd89977decc427b7d29bf02dccecef202ca8badeb7efdc44c59c24f9",
    "model.safetensors": "2d8e0be1fdf159d60d5087416e6f6277c5e30ce9e33a61c767a9a409e6c503c5",
}
LABELS = ("male", "female")


class ECAPAVoice:
    def __init__(self, folder):
        from safetensors.torch import load_file

        root = Path(folder)
        for name, expected in ASSETS.items():
            if sha256(root / name) != expected:
                raise ValueError(f"Unexpected pinned ECAPA asset: {name}")
        spec = importlib.util.spec_from_file_location(
            "instruct_ecapa_model", root / "model.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.ECAPA_gender(C=1024)
        self.model.load_state_dict(load_file(root / "model.safetensors"), strict=True)
        self.model.eval()
        if self.model.pred2gender != dict(enumerate(LABELS)):
            raise ValueError("Unexpected ECAPA classifier labels")

    def probabilities(self, wave):
        import torch

        signal = torch.as_tensor(wave, dtype=torch.float32)
        if signal.ndim != 1 or not signal.numel() or not torch.isfinite(signal).all():
            raise ValueError("ECAPA requires a finite mono waveform at 16 kHz")
        with torch.inference_mode():
            scores = self.model(signal[None]).softmax(dim=1)[0].tolist()
        return dict(zip(LABELS, scores, strict=True))
