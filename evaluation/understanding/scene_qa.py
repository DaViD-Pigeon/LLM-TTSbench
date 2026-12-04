from evaluation.metrics import macro, majority_answer, mean, short_answer
from llm_ttsbench.chat import model_text


def score(case, answer, ctx=None):
    ref = case["reference"]
    gold = majority_answer(ref)
    group = "short" if gold not in {"yes", "no"} else gold
    allowed = {gold, *(short_answer(x) for x in ref.get("aliases", []))}
    allowed.discard("")
    return {
        "group": group,
        "expected": gold,
        "score": 100 * int(short_answer(model_text(answer)) in allowed),
    }


def aggregate(rows):
    summary = macro(rows, "group", ("yes", "no", "short"))
    if summary["score"] is not None:
        g = summary["groups"]
        summary["score"] = (mean([g["yes"], g["no"]]) + g["short"]) / 2
    return summary
