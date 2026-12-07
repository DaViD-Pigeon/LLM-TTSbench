"""Measure waveform-only quality for a JSONL manifest of Basic TTS audio."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

RATE = 16_000
NISQA_METRICS = (
    "nisqa_mos",
    "nisqa_noisiness",
    "nisqa_discontinuity",
    "nisqa_coloration",
    "nisqa_loudness",
)


def score_audio(wave, utmos, dns, nisqa, *, device):
    import numpy as np
    import torch

    if not len(wave) or not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError("Expected a nonempty, finite, non-silent waveform")
    signal = torch.as_tensor(wave, dtype=torch.float32)
    with torch.inference_mode():
        dns_scores = dns(signal, RATE, personalized=False, num_threads=2)
        nisqa_scores = nisqa(signal, RATE).tolist()
        # UTMOSv2 selects crops using NumPy's random generator.
        np.random.seed(42)
        mos = utmos.predict(
            data=signal,
            sr=RATE,
            predict_dataset="sarulab",
            device=device,
            num_repetitions=1,
            remove_silent_section=False,
            verbose=False,
        ).item()
    scores = {
        "dnsmos_bak": float(dns_scores.reshape(-1, 4)[0, 2]),
        **dict(zip(NISQA_METRICS, nisqa_scores, strict=True)),
        "utmosv2": float(mos),
    }
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("A quality estimator returned a non-finite value")
    return scores


def make_quality_scorer(dnsmos_dir, nisqa_dir, utmos_checkpoint, *, device="cpu"):
    import torchmetrics.functional.audio.dnsmos as dns
    import torchmetrics.functional.audio.nisqa as nisqa
    import utmosv2

    from llm_ttsbench.audio import read_at_rate

    dns.DNSMOS_DIR = str(Path(dnsmos_dir).resolve())
    nisqa.NISQA_DIR = str(Path(nisqa_dir).resolve())
    model = utmosv2.create_model(
        checkpoint_path=utmos_checkpoint, config="fusion_stage3", fold=0, device="cpu"
    ).eval()

    def measure(path):
        return score_audio(
            read_at_rate(path, RATE),
            model,
            dns.deep_noise_suppression_mean_opinion_score,
            nisqa.non_intrusive_speech_quality_assessment,
            device=device,
        )

    return measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Rows must include audio and its sha256")
    parser.add_argument("--out", type=Path, required=True, help="Per-audio output JSONL")
    parser.add_argument("--dnsmos-dir", type=Path, required=True)
    parser.add_argument("--nisqa-dir", type=Path, required=True)
    parser.add_argument("--utmos-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="Inference device for UTMOSv2")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    measure = make_quality_scorer(
        args.dnsmos_dir, args.nisqa_dir, args.utmos_checkpoint, device=args.device
    )
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("The audio manifest is empty")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as work:
        temp = Path(work) / args.out.name
        with temp.open("w", encoding="utf-8") as out:
            for index, row in enumerate(rows, 1):
                path = args.manifest.parent / row["audio"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Audio checksum mismatch: {path}")
                scores = measure(path)
                out.write(json.dumps({**row, **scores}, ensure_ascii=False, allow_nan=False) + "\n")
                if index % 10 == 0 or index == len(rows):
                    print(f"Scored {index}/{len(rows)} audio files", flush=True)
        temp.replace(args.out)


if __name__ == "__main__":
    main()
