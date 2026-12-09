"""Compatibility imports; the ASR protocol lives in evaluation.asr."""

from evaluation.asr.scoring import aggregate, score

__all__ = ["score", "aggregate"]
