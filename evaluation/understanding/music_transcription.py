from evaluation.events import note_score, overlaps, parse_list
from evaluation.metrics import macro
from utils.annotations import validate_notes


def score(case, answer, ctx=None):
    ref = case["reference"]
    gold = validate_notes(ref["notes"])
    group = ref.get("polyphony")
    if group is None:
        validate_notes(gold, offset=True)
        group = "poly" if overlaps(gold) else "mono"
    try:
        notes = validate_notes(parse_list(answer))
        error = None
    except (ValueError, KeyError, TypeError) as exc:
        notes, error = [], str(exc)
    result = note_score(gold, notes)
    return {**result, "invalid": error, "group": group, "score": 100 * result["f1"]}


def aggregate(rows):
    return macro(rows, "group", ("mono", "poly"))
