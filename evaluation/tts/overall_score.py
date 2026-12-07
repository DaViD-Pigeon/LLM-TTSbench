"""Calculate the 0–100 basic TTS score from measured metrics."""

import argparse
import json

from evaluation.metrics import finite, scale, unit

QUALITY_WEIGHTS = {"dnsmos_bak": 15, "nisqa_mos": 15, "utmosv2": 20}


def overall_quality_score(*, error_rate, measured, gt):
    """Score the Basic TTS 50/15/15/20 protocol with original-GT anchors."""
    error_rate = finite(error_rate)
    if error_rate < 0:
        raise ValueError("WER/CER cannot be negative")
    scores = {"accuracy_score": 50 * unit(1 - error_rate)}
    for metric, weight in QUALITY_WEIGHTS.items():
        anchor = finite(gt[metric])
        if anchor <= 1:
            raise ValueError(f"GT {metric} must exceed the lower bound of 1")
        scores[f"{metric}_score"] = weight * scale(measured[metric], 1, anchor)
    scores["overall_score"] = sum(scores.values())
    return scores


def overall_score(*, error_rate, dnsmos, gt_dnsmos, squim_pesq, gt_squim_pesq):
    error_rate = finite(error_rate)
    if error_rate < 0:
        raise ValueError("WER/CER cannot be negative")
    if finite(gt_dnsmos) <= 1 or finite(gt_squim_pesq) <= 1:
        raise ValueError("Both GT quality anchors must exceed the lower bound of 1")
    accuracy = 50 * unit(1 - error_rate)
    dns = 30 * scale(dnsmos, 1, gt_dnsmos)
    pesq = 20 * scale(squim_pesq, 1, gt_squim_pesq)
    return {
        "accuracy_score": accuracy,
        "dnsmos_score": dns,
        "squim_pesq_score": pesq,
        "overall_score": accuracy + dns + pesq,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    error = parser.add_mutually_exclusive_group(required=True)
    error.add_argument("--wer", type=float, help="English word error rate as a fraction")
    error.add_argument("--cer", type=float, help="Chinese character error rate as a fraction")
    for option in ("dnsmos", "gt-dnsmos", "squim-pesq", "gt-squim-pesq"):
        parser.add_argument(f"--{option}", type=float, required=True)
    args = parser.parse_args()
    scores = overall_score(
        error_rate=args.wer if args.wer is not None else args.cer,
        dnsmos=args.dnsmos,
        gt_dnsmos=args.gt_dnsmos,
        squim_pesq=args.squim_pesq,
        gt_squim_pesq=args.gt_squim_pesq,
    )
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
