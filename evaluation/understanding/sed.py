from evaluation.events import event_score, parse_list, scene_group
from evaluation.metrics import macro
from utils.annotations import validate_events


def score(case, answer, ctx=None):
    labels = case["input"]["labels"]
    gold = validate_events(case["reference"]["events"], labels)
    try:
        prediction = validate_events(parse_list(answer), labels)
        error = None
    except (ValueError, TypeError, KeyError) as exc:
        prediction, error = [], str(exc)
    result = event_score(gold, prediction, labels)
    return {**result, "invalid": error, "group": scene_group(gold), "score": 100 * result["f1"]}


def aggregate(rows):
    return macro(rows, "group", ("simple", "repeated", "overlap"))
