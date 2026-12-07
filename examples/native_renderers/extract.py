"""Materialize numerical native renderer inputs in an isolated, time-limited subprocess."""

import argparse
import ast
import builtins
import hashlib
import json
import math
import re
import resource
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NUMERIC = {
    "abs",
    "add",
    "amin",
    "amax",
    "arange",
    "arctan",
    "arctan2",
    "argmax",
    "argmin",
    "array",
    "asarray",
    "ascontiguousarray",
    "atleast_1d",
    "atleast_2d",
    "bincount",
    "bool_",
    "ceil",
    "clip",
    "column_stack",
    "concatenate",
    "convolve",
    "cos",
    "cosh",
    "cumsum",
    "diff",
    "e",
    "empty",
    "empty_like",
    "exp",
    "exp2",
    "expm1",
    "eye",
    "finfo",
    "flatnonzero",
    "float32",
    "float64",
    "floor",
    "full",
    "full_like",
    "geomspace",
    "gradient",
    "hanning",
    "hypot",
    "int8",
    "int32",
    "int64",
    "interp",
    "isclose",
    "isfinite",
    "linspace",
    "log",
    "log10",
    "log1p",
    "log2",
    "logspace",
    "matmul",
    "max",
    "maximum",
    "mean",
    "median",
    "meshgrid",
    "min",
    "minimum",
    "newaxis",
    "ones",
    "ones_like",
    "outer",
    "pad",
    "pi",
    "power",
    "quantile",
    "ravel",
    "repeat",
    "reshape",
    "rint",
    "roll",
    "round",
    "searchsorted",
    "sign",
    "sin",
    "sinc",
    "sinh",
    "sort",
    "sqrt",
    "square",
    "squeeze",
    "stack",
    "sum",
    "tan",
    "tanh",
    "tile",
    "transpose",
    "unique",
    "vstack",
    "where",
    "zeros",
    "zeros_like",
}
METHODS = {
    "T",
    "append",
    "astype",
    "clip",
    "copy",
    "count",
    "dot",
    "endswith",
    "extend",
    "fill",
    "flatten",
    "get",
    "index",
    "insert",
    "items",
    "join",
    "keys",
    "lower",
    "max",
    "mean",
    "min",
    "ndim",
    "pop",
    "ravel",
    "repeat",
    "reshape",
    "reverse",
    "round",
    "setdefault",
    "shape",
    "size",
    "sort",
    "split",
    "squeeze",
    "startswith",
    "strip",
    "sum",
    "tolist",
    "transpose",
    "update",
    "upper",
    "values",
}
MATH = {
    "acos",
    "asin",
    "atan",
    "atan2",
    "ceil",
    "cos",
    "e",
    "exp",
    "fabs",
    "floor",
    "isfinite",
    "log",
    "log10",
    "log2",
    "pi",
    "pow",
    "sin",
    "sqrt",
    "tan",
    "tanh",
}
NAMES = [
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "filter",
    "float",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "pow",
    "range",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csound_speech_prompt(fields):
    from prompts.tts import python_api

    path = Path(__file__).resolve().parent / "prompts/csound/prompt.txt"
    body, cue, utterance = path.read_text(encoding="utf-8").partition("\nUtterance: ")
    if not cue:
        raise ValueError("The Csound speech template must include an Utterance line")
    api = python_api(NUMERIC, METHODS, math_names=MATH)
    return f"{body.rstrip()}\n{api}\n{cue}{utterance}".format_map(fields)


def parse_source(raw):
    raw = raw.strip()
    # This extractor also runs standalone under Python's isolated mode.
    lines = raw.splitlines(keepends=True)
    for index, line in enumerate(lines):
        value = line.strip()
        if re.fullmatch(r"TRAE 排队中[：:]第\s*\d+\s*位(?:（[^）]*）)?", value):
            continue
        if index and value in {"", "排队结束，开始回答", "TRAE 排队结束，开始回答"}:
            continue
        raw = "".join(lines[index:]).strip()
        break
    else:
        raw = ""
    match = re.fullmatch(r"\s*[\x60]{3}(?:python|py)?\s*\n(.*?)[\x60]{3}\s*", raw, re.DOTALL)
    return (match[1] if match else raw).strip() + "\n"


def evaluate(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.With,
                ast.ClassDef,
                ast.Global,
                ast.AsyncFunctionDef,
            ),
        ):
            if (
                isinstance(node, ast.Import)
                and len(node.names) == 1
                and (node.names[0].name, node.names[0].asname) in {("numpy", "np"), ("math", None)}
            ):
                continue
            raise ValueError(f"unavailable syntax {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("private name")
        if isinstance(node, ast.Attribute):
            allowed = (
                NUMERIC
                if isinstance(node.value, ast.Name) and node.value.id == "np"
                else MATH
                if isinstance(node.value, ast.Name) and node.value.id == "math"
                else METHODS
            )
            if node.attr not in allowed:
                raise ValueError(f"unavailable numerical operation: {node.attr}")

    class StripImport(ast.NodeTransformer):
        def visit_Import(self, node):
            return ast.copy_location(ast.Pass(), node)

    if not any(isinstance(x, ast.FunctionDef) and x.name == "draw" for x in tree.body):
        raise ValueError("missing draw()")
    namespace = {
        "__builtins__": {k: getattr(builtins, k) for k in NAMES},
        "np": SimpleNamespace(**{k: getattr(np, k) for k in NUMERIC}),
        "math": SimpleNamespace(**{k: getattr(math, k) for k in MATH}),
    }
    # The AST and numerical namespace were checked above; the caller enforces a CPU limit.
    exec(compile(StripImport().visit(tree), "<native-draw>", "exec"), namespace)  # noqa: S102
    return namespace["draw"]()


def check_one(path, engine):
    resource.setrlimit(resource.RLIMIT_CPU, (12, 15))
    raw = path / "output.txt"
    receipt = json.loads((path / "response.json").read_text())
    if receipt["status"] != "ok" or receipt["tool_events"] or receipt["output_sha256"] != sha(raw):
        raise ValueError("missing or conflicting model response")
    source = parse_source(raw.read_text())
    (path / "draw.py").write_text(source)
    values = evaluate(source)
    master, wet, rt = map(float, values[:3])
    if not (-36 <= master <= 0 and 0 <= wet <= 0.75 and 0.2 <= rt <= 1.8):
        raise ValueError("invalid master/room")
    control = {"master_db": master, "wet": wet, "rt60": rt}
    if engine == "world":
        f0, sp, ap = (np.ascontiguousarray(v, dtype=np.float64) for v in values[3:])
        if (
            f0.ndim != 1
            or not 101 <= len(f0) <= 1601
            or sp.shape != ap.shape
            or sp.shape != (len(f0), 513)
        ):
            raise ValueError(f"WORLD array shape {f0.shape}, {sp.shape}, {ap.shape}")
        if (
            not all(np.isfinite(x).all() for x in (f0, sp, ap))
            or sp.min() < 0
            or ap.min() < 0
            or ap.max() > 1.00000001
            or f0.min() < 0
            or f0.max() > 1200
        ):
            raise ValueError("WORLD value range")
        np.savez_compressed(path / "world.npz", f0=f0, sp=sp, ap=ap)
        control["frames"] = len(f0)
    else:
        if engine in ("vtl", "vtl-native"):
            (control["tiers"],) = values[3:]
        elif engine == "praat":
            control["duration"], control["tiers"] = values[3:]
        else:
            control["duration"], control["events"] = values[3:]
    (path / "controls.json").write_text(
        json.dumps(control, allow_nan=False, default=lambda o: o.tolist()) + "\n"
    )
    (path / "extract.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "source_sha256": sha(raw),
                "controls_sha256": sha(path / "controls.json"),
            }
        )
        + "\n"
    )


def batch(run, engines, force=False):
    for e in engines:
        for path in sorted((run / e / "trials").glob("*")):
            if not (path / "response.json").exists():
                continue
            previous = path / "extract.json"
            if not force and (path / "controls.json").is_file() and previous.is_file():
                record = json.loads(previous.read_text())
                if (
                    record.get("status") == "ok"
                    and record["source_sha256"] == sha(path / "output.txt")
                    and record["controls_sha256"] == sha(path / "controls.json")
                ):
                    continue
            result = subprocess.run(
                [sys.executable, __file__, "--one", str(path), "--engine", e],
                capture_output=True,
                text=True,
                timeout=35,
                check=False,
            )
            if result.returncode:
                error = (result.stderr.strip().splitlines() or ["worker failed"])[-1]
                (path / "extract.json").write_text(
                    json.dumps({"status": "invalid_program", "error": error}) + "\n"
                )
                print(e, path.name, error, flush=True)
            else:
                print(e, path.name, "materialized", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path)
    p.add_argument("--engine", action="append", required=True)
    p.add_argument("--one", type=Path)
    p.add_argument(
        "--force",
        action="store_true",
        help="Evaluate the archived Python programs even when a valid materialization exists.",
    )
    args = p.parse_args()
    if args.one:
        check_one(args.one, args.engine[0])
    else:
        batch(args.run, args.engine, args.force)
