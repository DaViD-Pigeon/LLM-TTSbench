"""Run one restricted spectrogram drawing, then validate the numeric grid."""

import argparse
import ast
import builtins
from pathlib import Path
from types import SimpleNamespace

import numpy as np


NUMPY_NAMES = set("""
array asarray zeros ones full zeros_like ones_like full_like arange linspace
exp exp2 log log1p log10 sqrt sin cos tanh abs power floor ceil round clip
minimum maximum where interp sum mean max min stack concatenate outer
transpose reshape broadcast_to repeat tile sign argmax argmin diff gradient convolve
hanning float32 float64 int32 int64 pi newaxis array_split empty
isfinite isinf isnan nan_to_num pad mod fmod remainder nonzero flatnonzero
searchsorted signbit log2 hypot ceil floor linspace triu tril meshgrid quantile
logical_and logical_or logical_not logical_xor minimum maximum prod cumsum
indices eye zeros_like ones_like full_like repeat roll flip flipud fliplr
int8 int16 uint8 bool_ dot sinc rint add bincount
""".split())
ARRAY_MEMBERS = set("""
shape ndim size T astype reshape ravel flatten copy transpose sum mean max
min clip squeeze repeat argmax argmin append extend insert get keys items values fill dot random default_rng at
""".split())
EXTENDED_NUMPY_NAMES = {"apply_along_axis", "r_"}
EXTENDED_ARRAY_MEMBERS = {"startswith"}
NUMPY_ALIASES = {"hann": np.hanning}
BENCHMARK_RANDOM_ATTRIBUTES = {"random", "default_rng"}
BUILTINS = (
    "abs", "all", "any", "bool", "callable", "dict", "enumerate", "float", "int", "isinstance", "len", "list",
    "max", "min", "pow", "range", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "zip",
)
FORBIDDEN = (
    ast.Import, ast.ImportFrom, ast.Global, ast.ClassDef, ast.AsyncFunctionDef,
    ast.Await, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Delete,
)


def audit(source, extended_numeric=False):
    numpy_names = NUMPY_NAMES | EXTENDED_NUMPY_NAMES if extended_numeric else NUMPY_NAMES
    members = ARRAY_MEMBERS | EXTENDED_ARRAY_MEMBERS if extended_numeric else ARRAY_MEMBERS
    tree = ast.parse(source)
    # A redundant numpy alias uses the same restricted np supplied by the runner.
    class RemoveRedundantAlias(ast.NodeTransformer):
        def visit_Import(self, node):
            if len(node.names)==1 and node.names[0].name=="numpy" and node.names[0].asname=="np":
                return ast.copy_location(ast.Pass(), node)
            return node

    tree = RemoveRedundantAlias().visit(tree)
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN):
            raise ValueError(f"Forbidden syntax {type(node).__name__} at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Private name {node.id} at line {node.lineno}")
        if isinstance(node, ast.Attribute):
            is_numpy = isinstance(node.value, ast.Name) and node.value.id == "np"
            allowed = numpy_names | NUMPY_ALIASES.keys() | {"random"} if is_numpy else members
            if node.attr not in allowed or not isinstance(node.ctx, ast.Load):
                raise ValueError(f"Forbidden attribute {node.attr} at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "default_rng":
            if len(node.args)!=1 or node.keywords or not isinstance(node.args[0], ast.Constant) or type(node.args[0].value) is not int:
                raise ValueError("Only an explicit integer seed is supported")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ValueError(f"Decorated function at line {node.lineno}")
    return compile(tree, "<model-drawing>", "exec")


def numeric_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level==0 and (name=="numpy" or name.startswith("numpy.")):
        return builtins.__import__(name,globals,locals,fromlist,level)
    raise ImportError(f"Unexpected lazy dependency: {name}")

def draw(path, bins=1025, max_frames=600, extended_numeric=False, *, min_frames=20, db_floor=None):
    numpy_names = NUMPY_NAMES | EXTENDED_NUMPY_NAMES if extended_numeric else NUMPY_NAMES
    safe_builtins = {name: getattr(builtins, name) for name in BUILTINS}
    safe_builtins["__import__"] = numeric_import
    namespace = {
        "__builtins__": safe_builtins,
        "np": SimpleNamespace(**{name: getattr(np, name) for name in numpy_names}, **NUMPY_ALIASES,
                              random=SimpleNamespace(default_rng=np.random.default_rng)),
    }
    exec(audit(path.read_text(), extended_numeric), namespace)
    grid = np.asarray(namespace["draw"]())
    if grid.ndim != 2 or grid.shape[0] != bins or not min_frames <= grid.shape[1] <= max_frames:
        raise ValueError(f"Invalid grid shape: {grid.shape}")
    if not np.issubdtype(grid.dtype, np.floating) or not np.isfinite(grid).all():
        raise ValueError("Expected a finite real floating-point grid")
    if db_floor is not None:
        if grid.min() < db_floor or grid.max() > 0:
            raise ValueError(f"Expected spectrogram values in [{db_floor}, 0] dB")
        if grid.max() == db_floor:
            raise ValueError("Spectrogram is entirely at the silence floor")
    elif grid.min() < 0 or not 0.1 <= grid.max() <= 1024:
        raise ValueError(f"Invalid linear magnitude range: {grid.min():g} to {grid.max():g}")
    return grid.astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bins", type=int, default=1025)
    parser.add_argument("--min-frames", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--db-floor", type=int)
    parser.add_argument("--extended-numeric", action="store_true")
    args = parser.parse_args()
    np.save(args.output, draw(args.source, args.bins, args.max_frames, args.extended_numeric,
                              min_frames=args.min_frames, db_floor=args.db_floor),
            allow_pickle=False)
