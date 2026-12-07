"""Evaluate archived responses without contacting the model under test."""

import hashlib
import importlib
import json
from collections import defaultdict
from pathlib import Path

from evaluation.backends import AudioScorers, ScorerUnavailable
from evaluation.metrics import component_means, mean
from llm_ttsbench.chat import model_text
from prompts import GENERATION, UNDERSTANDING, direction
from utils.manifest import input_signature


class PendingPartner(Exception):
    pass


class Context:
    def __init__(self, rows, base, run, audio):
        self.base, self.run, self.audio = Path(base), Path(run), audio
        self.rows = rows
        self.pairs = defaultdict(list)
        for row in rows:
            if row.get("pair_id") is not None:
                self.pairs[(row["task"], row["pair_id"])].append(row)

    def partner_wav(self, case):
        members = self.pairs[(case["task"], case["pair_id"])]
        if len(members) != 2:
            raise ValueError(f"Expected two InstructTTS cases in {case['pair_id']}")
        a, b = members
        controls = [row["reference"]["control"] for row in members]
        if (
            any(a["input"][k] != b["input"][k] for k in ("language", "text"))
            or controls[0]["attribute"] != controls[1]["attribute"]
            or {v["direction"] for v in controls} != {"higher", "lower"}
        ):
            raise ValueError(
                "Paired controls require the same language/text/attribute and opposite directions"
            )
        other = a if b["id"] == case["id"] else b
        folder = self.run / other["task"] / other["id"]
        receipt = folder / "response.json"
        if not receipt.exists():
            raise PendingPartner(other["id"])
        record = json.loads(receipt.read_text())
        status = record["status"]
        if status in {"ok", "invalid_output"} and record["input_sha256"] != input_signature(other):
            raise ValueError(f"Manifest input differs from the paired request: {folder}")
        if status == "invalid_output":
            return None
        if status != "ok":
            raise PendingPartner(other["id"])
        return checked_audio(folder)


def checked_audio(folder):
    path = folder / "audio.wav"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = json.loads((folder / "render.json").read_text())
    if digest != receipt["audio_sha256"]:
        raise ValueError(f"Rendered WAV checksum mismatch: {folder}")
    return path


def evaluate(rows, base, run, audio=None):
    rows = list(rows)
    ctx = Context(rows, base, run, audio or AudioScorers())
    grouped = defaultdict(list)
    for case in rows:
        grouped[case["task"]].append(case)
    tasks = {}
    models, modes = set(), set()
    for task, cases in grouped.items():
        module = f"evaluation.{direction(task)}.{task}"
        if task == "tts":
            paired = [bool(case.get("reference", {}).get("audio")) for case in cases]
            if any(paired) and not all(paired):
                raise ValueError("Do not mix GT-backed and legacy basic TTS cases in one task")
            if all(paired):
                module = "evaluation.tts.scoring"
        if task == "instruct_tts" and ctx.audio.config.get("instruct_tts_protocol") == "v1":
            module = "evaluation.instruct_tts.scoring"
        operator = importlib.import_module(module)
        scored, pending = [], []
        for case in cases:
            folder = Path(run) / task / case["id"]
            receipt = folder / "response.json"
            meta = json.loads(receipt.read_text()) if receipt.is_file() else {"status": "missing"}
            status = meta["status"]
            if status in {"ok", "invalid_output"} and meta["input_sha256"] != input_signature(case):
                raise ValueError(f"Manifest input differs from the recorded request: {folder}")
            if status not in {"ok", "invalid_output"}:
                pending.append({"id": case["id"], "status": status})
                continue
            if meta.get("requested_model"):
                models.add(meta["requested_model"])
            if task not in GENERATION and meta.get("mode"):
                modes.add(meta["mode"])
            if len(models) > 1 or len(modes) > 1:
                raise ValueError("A report must use one model and one understanding input mode")
            if "request_sha256" in meta:
                archived = json.loads((folder / "request.json").read_text())
                data = json.dumps(archived, sort_keys=True, ensure_ascii=False).encode()
                if hashlib.sha256(data).hexdigest() != meta["request_sha256"]:
                    raise ValueError(f"Archived request checksum mismatch: {folder}")
            try:
                if task in GENERATION:
                    content = checked_audio(folder) if status == "ok" else None
                else:
                    content = ""
                    if status == "ok":
                        raw = (folder / "output.txt").read_bytes()
                        if hashlib.sha256(raw).hexdigest() != meta["output_sha256"]:
                            raise ValueError(f"Saved answer checksum mismatch: {folder}")
                        content = model_text(raw.decode("utf-8"))
            except FileNotFoundError as exc:
                pending.append({"id": case["id"], "status": "missing_artifact", "error": str(exc)})
                continue
            try:
                metrics = operator.score(case, content, ctx)
            except PendingPartner as exc:
                pending.append({"id": case["id"], "status": "missing_partner", "partner": str(exc)})
                continue
            except (ScorerUnavailable, FileNotFoundError, ImportError) as exc:
                pending.append(
                    {"id": case["id"], "status": "scorer_unavailable", "error": str(exc)}
                )
                continue
            scored.append({"id": case["id"], "status": status, **metrics})
        summary = operator.aggregate(scored) if scored else {"score": None}
        if pending:
            summary["score"] = None
        tasks[task] = {
            **summary,
            "n": len(cases),
            "metrics": component_means(task, scored),
            "pending": pending,
            "cases": scored,
        }

    def family(names):
        values = [tasks.get(t, {}).get("score") for t in names]
        return mean(values) if None not in values else None

    gen, understanding = family(GENERATION), family(UNDERSTANDING)
    return {
        "protocol": "spectrogram-programs-12-v1",
        "model": next(iter(models), None),
        "understanding_input": next(iter(modes), None),
        "generation": gen,
        "understanding": understanding,
        "overall": (gen + understanding) / 2
        if gen is not None and understanding is not None
        else None,
        "tasks": tasks,
    }
