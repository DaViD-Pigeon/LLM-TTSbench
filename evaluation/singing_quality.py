"""Load the official SingMOS-Pro v1.1.2 predictor from a verified offline cache."""
import hashlib
from pathlib import Path

MODEL_HASH = "85be234135b95d0264269d5f5ce00a361ae8fbd5ed4e6551f13cc6ce3b198f6a"
UPSTREAM_URL = "https://huggingface.co/s3prl/converted_ckpts/resolve/main/wav2vec_vox_new.pt"
UPSTREAM_HASH = "ba1dd46c4bfc9588b6679b66fa5a1e217d285f260117771dc19e1208fa2421cb"
AUTHOR_FILES = {
    "hubconf.py": "e3c8432f8305b605ab3fb60db338cd45b2a4172c93230d05162c590ad6fa7bda",
    "singmos/ssl_mos/singmos_pro.py": "b16eec567485d6ac02ccd00b1716aee97646647b78dbe5b6e0032619f56561a6",
    "singmos/ssl_mos/singmos_v1.py": "571482252975078c0ee31bc4d406417e2c34a75be373aa8ce22c33b140819ac6",
    "singmos/ssl_mos/utils.py": "837ad57ff2bd3890381292447efb8217a902fca30fb6a13a6cf66833a3687c52",
}


def verify(path, expected):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SingMOS asset: {Path(path).name}")


def load_model(repo, ckpt, cache):
    import torch
    from s3prl.util import download

    for name, expected in AUTHOR_FILES.items():
        verify(Path(repo) / name, expected)
    verify(ckpt, MODEL_HASH)
    cache_name = hashlib.sha256(UPSTREAM_URL.encode()).hexdigest() + ".wav2vec_vox_new.pt"
    verify(Path(cache) / cache_name, UPSTREAM_HASH)
    download.set_dir(cache)
    return torch.hub.load(str(repo), "singmos_pro", source="local", pretrained=False,
                          model_path=str(ckpt)).cpu().eval()
