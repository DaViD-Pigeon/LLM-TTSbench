from collections import defaultdict

from evaluation.metrics import mean
from llm_ttsbench.chat import model_text


def score(case, answer, ctx=None):
    options = case["input"]["options"]
    expected = case["reference"]["answer"]
    if expected not in [chr(65 + i) for i in range(len(options))]:
        raise ValueError("Gold choice must be an option letter")
    choice = model_text(answer).strip().upper().rstrip(".")
    return {
        "pair_id": case["pair_id"],
        "expected": expected,
        "choice": choice,
        "question": case["input"]["question"],
        "options": options,
        "score": 100 * int(choice == expected),
    }


def aggregate(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    complete = 0
    missing = []
    for key, items in pairs.items():
        if len(items) == 1:
            missing.append(key)
            continue
        if (
            len(items) != 2
            or items[0]["options"] != items[1]["options"]
            or items[0]["question"] != items[1]["question"]
            or items[0]["expected"] == items[1]["expected"]
        ):
            raise ValueError(f"Invalid counterfactual pair {key}")
        complete += all(i["score"] == 100 for i in items)
    return {
        "score": 100 * complete / len(pairs) if pairs and not missing else None,
        "pairs_correct": complete,
        "pairs": len(pairs),
        "incomplete_pairs": missing,
        "single_accuracy": mean(i["score"] / 100 for i in rows) if rows else None,
    }
