"""Maximum-cardinality one-to-one matching. Repeated and overlapping events may coexist."""

import json
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from llm_ttsbench.chat import model_text
from utils.annotations import validate_events, validate_notes


def parse_list(text):
    text = model_text(text)
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return json.loads(fence[1] if fence else text)


def _score(gold, predicted, predicate):
    if not gold:
        raise ValueError("Benchmark clips require at least one reference event")
    tp = 0
    if predicted:
        valid = np.array([[predicate(g, p) for p in predicted] for g in gold], dtype=np.int8)
        rows, cols = linear_sum_assignment(valid, maximize=True)
        tp = int(valid[rows, cols].sum())
    fp, fn = len(predicted) - tp, len(gold) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn)}


def note_score(gold, predicted, *, offset=False, instrument=False):
    validate_notes(gold, offset=offset, instrument=instrument)
    validate_notes(predicted, offset=offset, instrument=instrument)

    def matches(a, b):
        return (
            a["pitch"] == b["pitch"]
            and abs(a["onset"] - b["onset"]) <= 0.05 + 1e-9
            and (not instrument or a["instrument"] == b["instrument"])
            and (
                not offset
                or abs(a["offset"] - b["offset"])
                <= max(0.05, 0.2 * (a["offset"] - a["onset"])) + 1e-9
            )
        )

    return _score(gold, predicted, matches)


def event_score(gold, predicted, labels):
    validate_events(gold, labels)
    validate_events(predicted, labels)

    def matches(a, b):
        intersection = max(0, min(a["offset"], b["offset"]) - max(a["onset"], b["onset"]))
        union = max(a["offset"], b["offset"]) - min(a["onset"], b["onset"])
        return a["label"] == b["label"] and intersection >= 0.5 * union - 1e-12

    return _score(gold, predicted, matches)


def overlaps(events):
    end = -1.0
    for e in sorted(events, key=lambda v: v["onset"]):
        if e["onset"] < end:
            return True
        end = max(end, e["offset"])
    return False


def scene_group(events):
    if overlaps(events):
        return "overlap"
    return "repeated" if len({e["label"] for e in events}) < len(events) else "simple"
