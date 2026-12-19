"""Correct the pre-freeze smoke shape check without repeating inference."""

import numpy as np
from scripts.phase14_common import BASE, VERSIONS, read, save, check, prepare, require

if __name__ == "__main__":
    a = np.resize(np.array([3, 1, 7, 2, 7, 4], np.float16), 193)
    for v in VERSIONS:
        out = BASE / "environment" / v
        rows = {}
        for label, r in read(out / "preflight.json")["smoke"].items():
            n = label.split("_")[0]
            shapes = [list(o.shape) for o in prepare(a, n, 5, 128)[1]().outputs]
            require(shapes == [[1, 5], [1, 1, 5]], "unexpected graph")
            rows[label] = check(a, n, 5, np.array(r["values"]), np.array(r["ids"]))
        save(out / "shape_review.json", rows)
        print(v, [k for k, r in rows.items() if not r["complete"]])
