"""Evaluate archived responses without contacting the model under test."""

import hashlib
import importlib
import json
from collections import defaultdict
from pathlib import Path

from evaluation.backends import AudioScorers, ScorerUnavailable
from evaluation.metrics import component_means, mean
from evaluation.text_errors import TEXT_PROTOCOL
from evaluation.tts import PROTOCOL_LEGACY, PROTOCOL_V2, resolve_protocol
from llm_ttsbench.chat import model_text
from prompts import GENERATION, UNDERSTANDING, direction
from utils.manifest import input_signature
from utils.run_archive import case_id, component, sha256


class PendingPartner(Exception):
    pass


class Context:
    def __init__(self, rows, base, run, audio, archive=None):
        self.archive = archive
        self.base, self.run, self.audio = Path(base), Path(run), audio
        self.rows = rows
        self.pairs = defaultdict(list)
        for row in rows:
            if row.get("pair_id") is not None:
                self.pairs[(row["task"], row["pair_id"])].append(row)

    def folder(self, case):
        return self.archive.folder(case) if self.archive else self.run / case["task"] / case["id"]

    def response(self, case):
        folder = self.folder(case)
        path = folder / "response.json"
        if not path.is_file():
            return {"status": "missing"}
        meta = json.loads(path.read_text())
        if self.archive:
            self.archive.check_receipt(case, meta)
        if meta["status"] in {"ok", "invalid_output"} and meta["input_sha256"] != input_signature(case):
            raise ValueError(f"Manifest input differs from the recorded request: {folder}")
        return meta

    def candidate_audio(self, case, meta):
        folder = self.folder(case)
        if self.archive and sha256(folder / component(meta["source_file"])) != meta["source_sha256"]:
            raise ValueError(f"Archived source checksum mismatch: {folder}")
        return checked_audio(folder)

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
        record = self.response(other)
        status = record["status"]
        if status == "invalid_output":
            return None
        if status != "ok":
            raise PendingPartner(other["id"])
        return self.candidate_audio(other, record)


def checked_audio(folder):
    path = folder / "audio.wav"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = json.loads((folder / "render.json").read_text())
    if digest != receipt["audio_sha256"]:
        raise ValueError(f"Rendered WAV checksum mismatch: {folder}")
    return path


def evaluate(rows, base, run, audio=None, *, archive=None):
    rows = list(rows)
    ctx = Context(rows, base, run, audio or AudioScorers(), archive)
    grouped = defaultdict(list)
    for case in rows:
        grouped[case["task"]].append(case)
    tasks = {}
    models, modes = set(), set()
    for task, cases in grouped.items():
        module = f"evaluation.{direction(task)}.{task}"
        if task == "asr":
            module = "evaluation.asr.scoring"
        if task == "tts":
            protocol = resolve_protocol(ctx.audio.config.get("tts_protocol", PROTOCOL_V2))
            if protocol != PROTOCOL_LEGACY:
                module = "evaluation.tts.scoring"
        if task == "instruct_tts" and (ctx.audio.config.get("instruct_tts_protocol") == "v1" or
                all("gt_audio" in c and "metric" in c.get("rubric", {}) for c in cases)):
            module = "evaluation.instruct_tts.scoring"
        operator = importlib.import_module(module)
        scored, pending = [], []
        for case in cases:
            folder = ctx.folder(case)
            meta = ctx.response(case)
            status = meta["status"]
            identity = {"id": case["id"]}
            if archive:
                identity["case_id"] = case_id(case)
            if status not in {"ok", "invalid_output"}:
                pending.append({**identity, "status": status})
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
                    content = ctx.candidate_audio(case, meta) if status == "ok" else None
                else:
                    content = ""
                    if status == "ok":
                        raw = (folder / "output.txt").read_bytes()
                        if hashlib.sha256(raw).hexdigest() != meta["output_sha256"]:
                            raise ValueError(f"Saved answer checksum mismatch: {folder}")
                        content = model_text(raw.decode("utf-8"))
            except FileNotFoundError as exc:
                pending.append({**identity, "status": "missing_artifact", "error": str(exc)})
                continue
            try:
                metrics = operator.score(case, content, ctx)
            except PendingPartner as exc:
                pending.append({**identity, "status": "missing_partner", "partner": str(exc)})
                continue
            except (ScorerUnavailable, FileNotFoundError, ImportError) as exc:
                pending.append(
                    {**identity, "status": "scorer_unavailable", "error": str(exc)}
                )
                continue
            scored.append({**identity, "status": status, **metrics})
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
        **({"archive_model": archive.model, "renderer": archive.renderer} if archive else {}),
        "protocol": "spectrogram-programs-12-v1",
        "speech_text_protocol": TEXT_PROTOCOL,
        "model": next(iter(models), archive.model if archive else None),
        "understanding_input": next(iter(modes), None),
        "generation": gen,
        "understanding": understanding,
        "overall": (gen + understanding) / 2
        if gen is not None and understanding is not None
        else None,
        "tasks": tasks,
    }
