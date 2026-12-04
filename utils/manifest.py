"""Portable JSONL manifests; private scoring fields never enter prompt construction."""

import hashlib
import json
import re
from pathlib import Path

from prompts import direction


def load_manifest(path, tasks=None):
    path = Path(path)
    seen, rows = set(), []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            task, ident = row["task"], row["id"]
            direction(task)
            if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", ident):
                raise ValueError("id must be a safe case identifier")
            if not isinstance(row["input"], dict) or not isinstance(row.get("reference", {}), dict):
                raise TypeError("input and reference must be JSON objects")
            if (task, ident) in seen:
                raise ValueError("duplicate (task, id)")
            seen.add((task, ident))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{index}: {exc}") from exc
        if not tasks or task in tasks:
            rows.append(row)
    if not rows:
        raise ValueError("No cases selected")
    return rows


def input_signature(case):
    public = {"id": case["id"], "task": case["task"], "input": case["input"]}
    return hashlib.sha256(
        json.dumps(public, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
