"""Untimed feasibility only on the original development vector, never the timed panel."""

import sys
import numpy as np
from scripts.phase14_common import BASE, ROOT, save, sha, reference, now
from scripts.phase14_environment import environment, modules, portable
from scripts.evaluate_precision_repair import IntegerRunner
from cats_npu.precision_topk import PrecisionNPUTopK

if __name__ == "__main__":
    v = sys.argv[1]
    c, env = environment(v)
    path = ROOT / "results/phase5/sift1m/q0000_n1000000_neg_l2_f16.npy"
    a = np.load(path)
    t = reference(a, 10)
    result = dict(
        utc=now(),
        version=v,
        host=env,
        dev_input=path.relative_to(ROOT).as_posix(),
        sha256=sha(path),
        expected=t.tolist(),
        observations={},
    )
    for kind, ctor in [("fp32", PrecisionNPUTopK), ("int32", IntegerRunner)]:
        row = result["observations"][kind] = {}
        try:
            r = ctor(len(a), 10, 256)
            row["devices"] = r.execution_devices
            y = r.run(a)
            ids = y if isinstance(y, np.ndarray) else y.indices
            row.update(ids=ids.tolist(), correct=bool(np.array_equal(ids, t)))
        except Exception as e:
            row["error"] = portable(repr(e))
    result["modules"] = modules(v)
    save(BASE / "performance" / v / "feasibility.json", result)
    print(v, result["observations"])
