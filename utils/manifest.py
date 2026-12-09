"""Load runtime manifests, published generation/ASR data and source ASR cases."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from prompts import direction
from evaluation.text_errors import language
from utils.run_archive import INTERNAL_TASK, case_id, component


@lru_cache(maxsize=1)
def _tta_ids():
    return json.loads(Path(__file__).with_name("tta_case_ids.json").read_text())


def _release_row(row, path):
    if "task" in row:
        if row["task"] == "asr" and "input" not in row:
            return {**row, "id": row.get("id", row["case_id"]),
                    "input": {"audio": row["audio_path"],
                              "language": language(row.get("language", row.get("stratum")))},
                    "reference": {"text": row["gt"]["text"]}}
        if row["task"] == "tta" and row.get("id") in _tta_ids():
            reference = row.get("reference", {})
            if path.parent.name == "manifests" and reference.get("audio", "").startswith("audio/"):
                reference = {**reference, "audio": "tta/" + reference["audio"]}
            return {**row, "case_id": _tta_ids()[row["id"]], "reference": reference}
        return row
    audio = PurePosixPath(row["gt_audio"])
    if len(audio.parts) != 3 or audio.parts[1] != "gt_wavs" or audio.suffix != ".wav":
        raise ValueError("Expected <task>/gt_wavs/<split>#<group>#<number>.wav")
    name = audio.parts[0]
    task = INTERNAL_TASK.get(name, name)
    match = re.fullmatch(r"(public|private)#([A-Za-z0-9_-]+)#([0-9]{3})", audio.stem)
    if not match or row.get("split", match[1]) != match[1]:
        raise ValueError(f"Invalid release case name: {audio.name}")
    split, group, _ = match.groups()
    reference = {"audio": str(audio.relative_to(name)) if path.parent.name == name else str(audio)}
    if task == "asr":
        lang = language(row.get("language", group))
        if lang != language(group) or ("stratum" in row and language(row["stratum"]) != lang):
            raise ValueError("ASR language must agree with the release filename and stratum")
        fields = {"audio": reference["audio"], "language": lang}
        reference = {"text": row["gt"]["text"]}
    elif task == "tts":
        fields = {"text": row["text"], "language": group}
    elif task == "instruct_tts":
        fields = {key: row[key] for key in ("language", "text", "instruction")}
        fields["attribute"] = row["rubric"]["attribute"]
        reference["control"] = row["rubric"]
    elif task == "svs":
        fields = {key: row[key] for key in ("language", "lyrics", "notes", "duration_s", "voice_gender")}
    elif task == "score_to_instrument":
        fields = {key: row[key] for key in ("notes", "duration_s")}
        reference["polyphony"] = row["polyphony"]
    elif task == "text_to_music":
        fields = {key: row[key] for key in ("description", "duration_s")}
    else:
        raise ValueError(f"Unexpected flat task: {name}")
    return {**row, "id": row.get("id", audio.stem), "case_id": audio.stem, "task": task,
            "split": split, "input": fields, "reference": reference}


def load_manifest(path, tasks=None, *, selected_case=None):
    path = Path(path)
    tasks = {INTERNAL_TASK.get(t, t) for t in tasks} if tasks else None
    seen, folders, rows = set(), set(), []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            # Source understanding manifests contain six tasks; ASR can be selected
            # without converting the other five source schemas into runtime rows.
            if tasks and "task" in raw and raw["task"] not in tasks:
                continue
            row = _release_row(raw, path)
            task, ident = row["task"], component(row["id"])
            direction(task)
            if not isinstance(row["input"], dict) or not isinstance(row.get("reference", {}), dict):
                raise TypeError("input and reference must be JSON objects")
            if task == "tta" and "rubric" in row and not isinstance(row["rubric"], dict):
                raise TypeError("rubric must be a JSON object")
            folder = (task, case_id(row).casefold())
            if (task, ident) in seen or folder in folders:
                raise ValueError("duplicate task/case identifier or archive path")
            seen.add((task, ident))
            folders.add(folder)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{index}: {exc}") from exc
        if (not tasks or task in tasks) and (selected_case is None or selected_case in (ident, case_id(row))):
            rows.append(row)
    if not rows:
        raise ValueError("No cases selected")
    return rows


def input_signature(case):
    public = {"id": case["id"], "task": case["task"], "input": case["input"]}
    return hashlib.sha256(
        json.dumps(public, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
