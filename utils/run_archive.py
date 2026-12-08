"""The candidate archive shared by producers and offline evaluators."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from prompts import GENERATION

PUBLIC_TASK = {task: {"tts": "basic_tts", "svs": "singing"}.get(task, task) for task in GENERATION}
INTERNAL_TASK = {name: task for task, name in PUBLIC_TASK.items()}


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._#-]*", value):
        raise ValueError(f"Expected a single archive name (letters, digits, dot, dash, # or underscore): {value!r}")
    return value


def case_id(case):
    return component(case.get("case_id", case["id"]))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class RunArchive:
    root: Path
    model: str
    renderer: str

    def __post_init__(self):
        component(self.model)
        component(self.renderer)

    def folder(self, case):
        return Path(self.root) / self.model / PUBLIC_TASK[case["task"]] / self.renderer / case_id(case)

    def identity(self, case):
        return {"archive_model": self.model, "renderer": self.renderer, "case_id": case_id(case)}

    def check_receipt(self, case, meta):
        expected = {**self.identity(case), "id": case["id"], "task": case["task"]}
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Receipt belongs to a different model, task, renderer or case: {self.folder(case)}")
