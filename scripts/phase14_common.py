"""Independent Phase 14 contracts. No Phase 13 execution path is modified."""

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from cats_npu.order_encoding import score_codes
from scripts.phase13_common import ROOT, sha, reference

OLD = ROOT / "results/phase13"
BASE = ROOT / "results/phase14"
VERSIONS = ["2026.4.1", "2026.3.1", "2026.2.1"]
NAMES = ["fp16", "promotion", "topk", "reshape", "combined", "int32"]
FIELDS = ["structure", "membership", "values", "stable", "returned_sorted", "source_sorted", "complete"]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(entries):
    for path, digest in entries.items():
        require(sha(ROOT / path) == digest, f"Digest mismatch {path}")


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths) if p.is_file()}


def source(a, name):
    require(
        a.dtype == np.float16 and a.ndim == 1 and np.isfinite(a).all(), "finite FP16 vector required"
    )
    return score_codes(a) if name == "int32" else a


def prepare(a, name, k, w):
    from scripts.probe_stable_integer_hierarchy import graph
    from scripts.probe_topk_numerical_path import build_model
    from cats_npu.precision_topk import build_precision_graph

    n = len(a)
    x = source(a, name)
    data = np.full(
        ((n + w - 1) // w, w), np.iinfo(np.int32).min if name == "int32" else -np.inf, x.dtype
    )
    data.flat[:n] = x

    def build():
        if name == "int32":
            return graph(n, k, w)
        if name == "fp16":
            return build_model(data.shape, k, np.float16, "hierarchy", True)
        return build_precision_graph(n, k, w)

    return data, build


def config(name):
    cfg = {"NPU_COMPILER_TYPE": "PLUGIN"}
    layers = {"topk": "TopK", "reshape": "Reshape", "combined": "TopK,Reshape"}.get(name)
    if layers:
        cfg["NPU_COMPILATION_MODE_PARAMS"] = "compute-layers-with-higher-precision=" + layers
    return cfg


def placement(executable, device):
    d = executable.get_property("EXECUTION_DEVICES")
    d = [d] if isinstance(d, str) else list(d)
    require(d == [device], f"Invalid {device} placement {d}")
    return d


def check(a, name, k, v, i):
    x = source(a, name)
    t = reference(a, k)
    structural = (
        v.shape == (1, k)
        and i.shape == (1, 1, k)
        and np.issubdtype(i.dtype, np.integer)
        and len(np.unique(i)) == k
        and np.all((i >= 0) & (i < len(a)))
    )
    if not structural:
        return dict.fromkeys(FIELDS, False)
    ids = i[0, 0]
    scores = a[ids]
    cutoff = a[t[-1]]
    checks = dict(
        structure=True,
        membership=bool(np.all(scores >= cutoff) and set(np.flatnonzero(a > cutoff)) <= set(ids)),
        values=np.array_equal(v[0], x[ids]),
        stable=np.array_equal(ids, t),
        returned_sorted=bool(np.all(v[0, :-1] >= v[0, 1:])),
        source_sorted=bool(np.all(scores[:-1] >= scores[1:])),
    )
    checks["complete"] = all(checks.values())
    return checks
