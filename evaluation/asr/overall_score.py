"""Equal language weighting after corpus-level edit-count accumulation."""

import math


def overall_score(*, english_wer, chinese_cer):
    if english_wer is None or chinese_cer is None:
        return None
    rates = (english_wer, chinese_cer)
    if any(not math.isfinite(rate) or rate < 0 for rate in rates):
        raise ValueError("Error rates must be finite and nonnegative")
    return 50 * sum(max(0.0, 1 - rate) for rate in rates)
