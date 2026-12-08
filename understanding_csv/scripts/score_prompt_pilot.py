"""Score pilot responses from local JSONL files using the case manifest.

Usage:
  python scripts/score_prompt_pilot.py --cases cases.jsonl \
      --results responses.jsonl --out scores
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from build_model_requests import read_jsonl


GROUP_FIELDS = ("model", "representation", "prompt_style")
ERROR_FIELDS = ("substitutions", "deletions", "insertions")
COUNT_FIELDS = ("tp", "fp", "fn")
SED_ONSET_S = 0.20
MUSIC_ONSET_S = 0.05
OFFSET_FRACTION = 0.20
TIMING_EPSILON = 1e-9


def unique_object(items: list[tuple]) -> dict:
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("Duplicate JSON key")
    return value


def reject_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")


def answer_key(case: dict) -> str:
    task = case["task"]
    if task == "speech_qa" or case.get("question_mode") == "spoken_mcq":
        return "choice"
    return {
        "asr": "text",
        "event_classification": "class",
        "event_detection": "events",
        "audio_qa": "answer",
        "music_transcription": "notes",
    }[task]


def valid_timing(row: dict, duration: float) -> bool:
    start, end = row["start_s"], row["end_s"]
    return (
        type(start) in (int, float)
        and type(end) in (int, float)
        and 0 <= start < end <= duration + TIMING_EPSILON
    )


def valid_answer(value: object, case: dict, key: str) -> bool:
    if key in {"text", "answer", "choice", "class"}:
        if not isinstance(value, str):
            return False
        if key in {"choice", "class"}:
            return value in case["options"]
        return key == "text" or bool(value.strip())

    if not isinstance(value, list):
        return False
    fields = {"class", "start_s", "end_s"} if key == "events" else {"pitch_midi", "start_s", "end_s", "voice"}
    for row in value:
        if not isinstance(row, dict) or row.keys() != fields or not valid_timing(row, case["duration_s"]):
            return False
        if key == "events":
            if not isinstance(row["class"], str) or row["class"] not in case["options"]:
                return False
        elif not (
            type(row["pitch_midi"]) is int
            and 0 <= row["pitch_midi"] <= 127
            and isinstance(row["voice"], str)
            and row["voice"].strip()
        ):
            return False
    return True


def parse_answer(case: dict, response: dict, key: str) -> tuple[str, object]:
    if response["status"] != "ok":
        return "response_error", None
    text = response.get("answer_text")
    if text is None or (isinstance(text, str) and not text.strip()):
        return "empty_answer", None
    if not isinstance(text, str):
        return "invalid_json", None
    try:
        obj = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return "invalid_json", None
    if not isinstance(obj, dict) or obj.keys() != {key} or not valid_answer(obj[key], case, key):
        return "invalid_schema", None
    return "valid", obj[key]


def normalize_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    return "".join(
        char if char.isalnum() or unicodedata.category(char).startswith("M") else " "
        for char in text
    ).split()


def edit_counts(reference: list[str], hypothesis: list[str]) -> dict:
    # Resolve equal-cost alignments in substitution, deletion, insertion order.
    previous = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, start=1):
        current = [(0, i, 0)]
        for j, hyp in enumerate(hypothesis, start=1):
            sub, delete, insert = previous[j - 1]
            if ref == hyp:
                current.append((sub, delete, insert))
                continue
            d_sub, d_del, d_ins = previous[j]
            i_sub, i_del, i_ins = current[j - 1]
            current.append(min(
                (sub + 1, delete, insert), (d_sub, d_del + 1, d_ins), (i_sub, i_del, i_ins + 1),
                key=sum,
            ))
        previous = current
    return dict(zip(ERROR_FIELDS, previous[-1]))


def ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def with_error_rate(counts: dict) -> dict:
    return {**counts, "error_rate": ratio(sum(counts[k] for k in ERROR_FIELDS), counts["reference_units"])}


def score_asr(reference: str, hypothesis: str, language: str) -> dict:
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    if language == "zh":
        ref, hyp = list("".join(ref)), list("".join(hyp))
    return with_error_rate({**edit_counts(ref, hyp), "reference_units": len(ref)})


def temporal_counts(reference: list[dict], prediction: list[dict], label: str, onset: float,
                    offset: float | None) -> dict:
    eligible = []
    for ref in reference:
        offset_limit = None if offset is None else max(offset, OFFSET_FRACTION * (ref["end_s"] - ref["start_s"]))
        eligible.append([
            i for i, pred in enumerate(prediction)
            if ref[label] == pred[label] and abs(ref["start_s"] - pred["start_s"]) <= onset + TIMING_EPSILON
            and (offset_limit is None or abs(ref["end_s"] - pred["end_s"]) <= offset_limit + TIMING_EPSILON)
        ])

    matched = {}

    def augment(ref_index: int, visited: set[int]) -> bool:
        for guess in eligible[ref_index]:
            if guess in visited:
                continue
            visited.add(guess)
            if guess not in matched or augment(matched[guess], visited):
                matched[guess] = ref_index
                return True
        return False

    tp = sum(augment(i, set()) for i in range(len(reference)))
    return {"tp": tp, "fp": len(prediction) - tp, "fn": len(reference) - tp}


def with_detection_rates(counts: dict) -> dict:
    tp, fp, fn = (counts[k] for k in COUNT_FIELDS)
    return {**counts, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def sum_counts(rows, fields) -> dict:
    total = dict.fromkeys(fields, 0)
    for row in rows:
        for key in fields:
            total[key] += row[key]
    return total


def sed_score(reference: list[dict], prediction: list[dict], valid: bool) -> dict:
    refs, preds = defaultdict(list), defaultdict(list)
    for event in reference:
        refs[event["class"]].append(event)
    for event in prediction:
        preds[event["class"]].append(event)
    by_class = {label: temporal_counts(refs[label], preds[label], "class", SED_ONSET_S, SED_ONSET_S)
                for label in sorted(refs.keys() | preds.keys())}
    counts = sum_counts(by_class.values(), COUNT_FIELDS)
    return {"micro": with_detection_rates(counts), "by_class": by_class,
            "exact": valid and counts["fp"] == counts["fn"] == 0}


def score_case(case: dict, response: dict) -> dict:
    key = answer_key(case)
    parse_status, answer = parse_answer(case, response, key)
    reference = case["gt"][key]
    subtask = case.get("stratum")
    if key == "text":
        if subtask not in {"en", "zh"}:
            raise ValueError(f"{case['case_id']}: expected 'en' or 'zh' ASR stratum")
        score = score_asr(reference, answer or "", subtask)
    elif key == "events":
        score = sed_score(reference, answer or [], parse_status == "valid")
    elif key == "notes":
        score = {
            "pitch_onset": with_detection_rates(temporal_counts(reference, answer or [], "pitch_midi", MUSIC_ONSET_S, None)),
            "pitch_onset_offset": with_detection_rates(temporal_counts(reference, answer or [], "pitch_midi", MUSIC_ONSET_S, MUSIC_ONSET_S)),
        }
    else:
        if key == "answer" and answer is not None:
            answer, reference = normalize_words(answer), normalize_words(reference)
        score = {"correct": parse_status == "valid" and reference == answer}
        if key == "class":
            subtask = reference
    return {
        **{field: response[field] for field in GROUP_FIELDS},
        "case_id": case["case_id"],
        "task": case["task"],
        "stratum": subtask,
        "pair_id": case.get("pair_id"),
        "pair_member": case.get("pair_member"),
        "response_status": response["status"],
        "finish_reason": response.get("finish_reason"),
        "parse_status": parse_status,
        "score": score,
    }


def quality(rows: list[dict]) -> dict:
    n = len(rows)
    statuses = Counter(row["response_status"] for row in rows)
    parses = Counter(row["parse_status"] for row in rows)
    ok = statuses["ok"]
    return {
        "attempts": n,
        "response_status_counts": dict(sorted(statuses.items())),
        "parse_status_counts": dict(sorted(parses.items())),
        "response_error_rate": ratio(n - ok, n),
        "empty_answer_rate_among_ok": ratio(parses["empty_answer"], ok),
        "invalid_json_rate_among_ok": ratio(parses["invalid_json"], ok),
        "invalid_schema_rate_among_ok": ratio(parses["invalid_schema"], ok),
        "json_valid_rate_among_ok": ratio(parses["invalid_schema"] + parses["valid"], ok),
        "schema_valid_rate_among_ok": ratio(parses["valid"], ok),
        "usable_answer_rate": ratio(parses["valid"], n),
    }


def by_stratum(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["stratum"]].append(row["score"])
    return grouped


def accuracy(values: list[bool]) -> dict:
    correct = sum(values)
    return {"count": len(values), "correct": correct, "accuracy": ratio(correct, len(values))}


def summarize_task(task: str, rows: list[dict]) -> dict:
    scores = [row["score"] for row in rows]
    strata = by_stratum(rows)
    if task == "asr":
        return {"by_language": {
            language: {"metric": "wer" if language == "en" else "cer", "cases": len(group),
                       **with_error_rate(sum_counts(group, (*ERROR_FIELDS, "reference_units")))}
            for language, group in sorted(strata.items())
        }}
    if task == "speech_qa":
        pairs = defaultdict(list)
        for row in rows:
            if row["pair_id"]:
                pairs[row["pair_id"]].append(row)
        complete = [pair for pair in pairs.values() if len(pair) == 2 and {r["pair_member"] for r in pair} == {"A", "B"}]
        return {"individual": accuracy([score["correct"] for score in scores]),
                "complete_pairs": accuracy([all(row["score"]["correct"] for row in pair) for pair in complete]),
                "incomplete_pair_count": len(pairs) - len(complete)}
    if task == "event_detection":
        labels = sorted({label for score in scores for label in score["by_class"]})
        classes = {
            label: with_detection_rates(sum_counts(
                (score["by_class"][label] for score in scores if label in score["by_class"]), COUNT_FIELDS
            )) for label in labels
        }
        return {"micro": with_detection_rates(sum_counts((s["micro"] for s in scores), COUNT_FIELDS)),
                "macro_f1": ratio(sum(c["f1"] for c in classes.values()), len(classes)), "by_class": classes,
                "exact_clips": accuracy([score["exact"] for score in scores])}
    if task == "music_transcription":
        def summarize_music(group):
            return {"cases": len(group), **{
                metric: with_detection_rates(sum_counts((score[metric] for score in group), COUNT_FIELDS))
                for metric in ("pitch_onset", "pitch_onset_offset")
            }}

        return {**summarize_music(scores), "by_voice_count": {
            name: summarize_music(group) for name, group in sorted(strata.items())
        }}
    breakdown = {name: accuracy([score["correct"] for score in group]) for name, group in sorted(strata.items())}
    overall = accuracy([score["correct"] for score in scores])
    if task == "event_classification":
        return {"overall": overall, "by_reference_label": breakdown,
                "macro_recall": ratio(sum(row["accuracy"] for row in breakdown.values()), len(breakdown))}
    public_scores = [breakdown[name]["accuracy"] for name in ("yes_no", "one_word") if name in breakdown]
    return {"overall": overall, "by_stratum": breakdown,
            "public_macro_accuracy": ratio(sum(public_scores), len(public_scores))}


def score_results(cases: list[dict], responses: list[dict]) -> tuple[list[dict], dict]:
    by_id = {case["case_id"]: case for case in cases}
    if len(cases) != len(by_id):
        raise ValueError("Duplicate case_id in the case manifest")
    groups = defaultdict(list)
    scored = []
    seen = set()
    for response in responses:
        group = tuple(response[field] for field in GROUP_FIELDS)
        case_id = response["case_id"]
        if case_id not in by_id:
            raise ValueError(f"Response references unknown case {case_id}")
        key = (*group, case_id)
        if key in seen:
            raise ValueError(f"Duplicate response record for {key}")
        seen.add(key)
        row = score_case(by_id[case_id], response)
        scored.append(row)
        groups[group].append(row)

    summary = {
        "scoring_version": "pilot_v1",
        "manifest_cases": len(cases),
        "scoring_policy": {
            "unrecorded_cases": "excluded_from_metrics",
            "failed_asr_response": "empty_transcript",
            "failed_exact_match_response": "incorrect",
            "failed_timed_list_response": "empty_prediction",
            "text_normalization": "Unicode NFKC, casefold, punctuation and spacing normalization",
            "sed_onset_tolerance_s": SED_ONSET_S,
            "sed_min_offset_tolerance_s": SED_ONSET_S,
            "music_onset_tolerance_s": MUSIC_ONSET_S,
            "music_min_offset_tolerance_s": MUSIC_ONSET_S,
            "offset_tolerance_reference_duration_fraction": OFFSET_FRACTION,
            "music_voice_labels_used_for_matching": False,
        },
        "groups": [],
    }
    for key, rows in sorted(groups.items()):
        tasks = defaultdict(list)
        for row in rows:
            tasks[row["task"]].append(row)
        summary["groups"].append({
            **dict(zip(GROUP_FIELDS, key)), **quality(rows),
            "unrecorded_manifest_case_ids": sorted(by_id.keys() - {row["case_id"] for row in rows}),
            "tasks": {task: {**quality(group), "metrics": summarize_task(task, group)}
                      for task, group in sorted(tasks.items())},
        })
    return scored, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cases = read_jsonl(args.cases)
    responses = [row for path in args.results for row in read_jsonl(path)]
    scored, summary = score_results(cases, responses)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "case_scores.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in scored), encoding="utf-8",
    )
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Scored {len(scored)} responses across {len(summary['groups'])} groups in {args.out}")


if __name__ == "__main__":
    main()
