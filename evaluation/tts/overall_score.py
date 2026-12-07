"""Calculate the 0–100 Basic TTS score from measured metrics."""

import argparse
import json
import math

from evaluation.metrics import finite, scale

QUALITY_WEIGHTS = {"dnsmos_bak": 15, "nisqa_mos": 15, "utmosv2": 20}
MOS_RANGE = (1, 5)
# The output range of TorchAudio's wideband SQUIM-PESQ head.
PESQ_RANGE = (1, 0.999 + 4 / (1 + math.exp(-1.3669 * 4.5 + 3.8224)))


def accuracy(error_rate):
    error_rate = finite(error_rate)
    if error_rate < 0:
        raise ValueError("WER/CER cannot be negative")
    return 1 - scale(error_rate, 0, 1)


def legacy_quality(dnsmos, squim_pesq):
    return scale(dnsmos, *MOS_RANGE), scale(squim_pesq, *PESQ_RANGE)


def overall_quality_score(*, error_rate, measured):
    """Score the 50/15/15/20 metric set with fixed MOS bounds."""
    scores = {"accuracy_score": 50 * accuracy(error_rate)}
    scores.update(
        (f"{metric}_score", weight * scale(measured[metric], *MOS_RANGE))
        for metric, weight in QUALITY_WEIGHTS.items()
    )
    return {**scores, "overall_score": sum(scores.values())}


def overall_score(*, error_rate, dnsmos, squim_pesq):
    """Score the 50/30/20 metric set with fixed DNSMOS and SQUIM bounds."""
    dns, pesq = legacy_quality(dnsmos, squim_pesq)
    scores = {
        "accuracy_score": 50 * accuracy(error_rate),
        "dnsmos_score": 30 * dns,
        "squim_pesq_score": 20 * pesq,
    }
    return {**scores, "overall_score": sum(scores.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts-protocol", choices=("v1", "v2"))
    error = parser.add_mutually_exclusive_group(required=True)
    error.add_argument("--wer", type=float, help="English word error rate as a fraction")
    error.add_argument("--cer", type=float, help="Chinese character error rate as a fraction")
    metrics = {
        "v1": ("dnsmos", "squim_pesq"),
        "v2": tuple(QUALITY_WEIGHTS),
    }
    for option in (*metrics["v1"], *metrics["v2"]):
        parser.add_argument(f"--{option.replace('_', '-')}", type=float)
    for option in ("gt-dnsmos", "gt-squim-pesq"):
        parser.add_argument(f"--{option}", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    protocol = args.tts_protocol or (
        "v1" if args.dnsmos is not None or args.squim_pesq is not None else "v2"
    )
    measured = {metric: getattr(args, metric) for metric in metrics[protocol]}
    missing = [f"--{metric.replace('_', '-')}" for metric, value in measured.items() if value is None]
    if missing:
        parser.error(f"{protocol} requires {', '.join(missing)}")
    error_rate = args.wer if args.wer is not None else args.cer
    if protocol == "v1":
        scores = overall_score(error_rate=error_rate, **measured)
    else:
        scores = overall_quality_score(error_rate=error_rate, measured=measured)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
