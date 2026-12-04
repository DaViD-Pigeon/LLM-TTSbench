from evaluation.metrics import macro
from llm_ttsbench.chat import model_text
from prompts import ESC10


def score(case, answer, ctx=None):
    labels = case["input"]["labels"]
    expected = case["reference"]["label"]
    if set(labels) != set(ESC10) or expected not in labels:
        raise ValueError("Reference label outside vocabulary")
    return {
        "label": expected,
        "labels": sorted(labels),
        "score": 100 * int(model_text(answer).casefold() == expected.casefold()),
    }


def aggregate(rows):
    labels = rows[0]["labels"]
    if any(x["labels"] != labels for x in rows):
        raise ValueError("Use a single fixed ESC-10 vocabulary per run")
    return macro(rows, "label", ESC10)
