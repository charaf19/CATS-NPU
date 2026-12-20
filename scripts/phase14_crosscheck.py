"""Independent offline checks of timing results, checkpoint and raw numerical replay."""

import csv
from itertools import combinations, product
from math import exp, log
from pathlib import Path
from statistics import median, fmean
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scripts.phase14_common import BASE, ROOT, VERSIONS, read, save, sha, require
from scripts.phase14_resume import P, checkpoint
from scripts.phase14_complete import OUT


def close(a, b):
    require(abs(a - b) < 1e-11, f"disagreement {a} != {b}")


def check_stats(values, row, plan):
    n = len(values)
    mean = fmean(values)
    close(row["ratio"], exp(mean))
    without = [exp(fmean(values[:i] + values[i + 1 :])) for i in range(n)]
    close(row["loo_low"], min(without))
    close(row["loo_high"], max(without))
    count = sum(
        abs(fmean(s * x for s, x in zip(signs, values, strict=True))) >= abs(mean) - 1e-14
        for signs in product([1, -1], repeat=n)
    )
    close(row["p"], count / 2**n)
    rng = np.random.default_rng(plan["seed"])
    samples = rng.choice(values, size=(plan["bootstrap"], n), replace=True)
    boot = np.sort(np.sum(samples, axis=1) / n)
    for label, p in [("lower", 0.025), ("upper", 0.975)]:
        idx = (len(boot) - 1) * p
        lo = int(idx)
        close(row[label], exp(boot[lo] + (idx - lo) * (boot[lo + 1] - boot[lo])))


def timing():
    plan = checkpoint()
    refs = {}
    for q in plan["queries"]:
        scores = np.load(ROOT / q["path"], allow_pickle=False)
        require(
            scores.shape == (plan["n"],) and scores.dtype == np.float16 and np.isfinite(scores).all(),
            "scores",
        )
        # Stable sorting alone preserves input order among tied original scores.
        refs[q["query_id"]] = np.argsort(-scores.astype(np.float64), kind="stable")[: plan["k"]].tolist()
    raw = {}
    total = 0
    for j, v in plan["schedule"]:
        for key, t in refs.items():
            rows = read(P / v / f"session{j:02d}" / (key + ".json"))["observations"]
            require(len(rows) == 48, "attempts")
            for r in rows:
                require(r["correct"] == (r.get("indices") == t), "stable ranking")
                raw.setdefault((v, r["method"], j, key), []).append(r)
                total += 1
    absolute = read(OUT / "absolute.json")
    require(len(absolute) == 18, "method count")
    medians = {}
    eligible = {}
    for row in absolute:
        v, m = row["version"], row["method"]
        obs = [x for (vv, mm, _, _), group in raw.items() if (vv, mm) == (v, m) for x in group]
        eligible[v, m] = all(x["accepted"] and x["correct"] for x in obs)
        timed = [x for x in obs if x["block"] >= 0]
        warm = [x for x in obs if x["block"] < 0]
        for records, field, prefix in [(timed, "timed", ""), (warm, "warmups", "warmup_")]:
            require(row[field] == len(records), "sample size")
            require(row[prefix + "rejected"] == sum(not x["accepted"] for x in records), "rejected")
            require(
                row[prefix + "wrong"] == sum(x["accepted"] and not x["correct"] for x in records),
                "wrong",
            )
        for j in range(1, 13):
            for qid in refs:
                vals = sorted(x["elapsed_ns"] for x in raw[v, m, j, qid] if x["block"] >= 0)
                require(len(vals) == 6, "timed repetitions")
                medians[v, m, j, qid] = (vals[2] + vals[3]) / 2
        close(
            median([d for (vv, mm, _, _), d in medians.items() if (vv, mm) == (v, m)]) / 1e6,
            row["median_ms"],
        )
        close(float(np.quantile([x["elapsed_ns"] for x in timed], 0.95)) / 1e6, row["p95_ms"])
    effects = {}
    for v in VERSIONS:
        for m in plan["methods"][1:]:
            effects[v, m + "/fp32"] = (
                [
                    fmean(log(medians[v, m, j, qid] / medians[v, "fp32", j, qid]) for qid in refs)
                    for j in range(1, 13)
                ]
                if eligible[v, m] and eligible[v, "fp32"]
                else None
            )
    for a, b in combinations(VERSIONS, 2):
        lft, rgt = effects[a, "int32/fp32"], effects[b, "int32/fp32"]
        effects[a + "/" + b, "interaction"] = (
            [x - y for x, y in zip(lft, rgt, strict=True)] if lft and rgt else None
        )
    checks = 0
    for file in ["P14-8", "interruption_sensitivity"]:
        rows = read(OUT / (file + ".json"))
        with (OUT / (file + ".csv")).open(encoding="utf8", newline="") as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) if v is not None else "" for k, v in row.items()} for row in rows],
                "CSV",
            )
        for row in rows:
            vals = effects[row["version"], row["contrast"]]
            require(row["eligible"] == (vals is not None), "eligibility")
            if vals is None:
                require(row["ratio"] is None, "invalid pair")
                continue
            x = {
                "full": vals,
                "omit_05": vals[:4] + vals[5:],
                "before_pause": vals[:5],
                "after_pause": vals[5:],
            }[row.get("subset", "full")]
            check_stats(x, row, plan)
            checks += 1
    return dict(
        observations=total, statistics_rows=checks, absolute_rows=len(absolute), medians=len(medians)
    )


def compare(path, reference):
    names = []
    for file in sorted(path.rglob("*")):
        if file.is_file():
            name = file.relative_to(path)
            require(sha(file) == sha(reference / name), f"replay drift {name}")
            names.append(name.as_posix())
    return names


def replay():
    from scripts.phase14_complete import analyze
    from scripts.phase14_analyze import analyze as panel
    from scripts.phase14_audit import audit
    from scripts.phase14_figures import render

    report = timing()
    with TemporaryDirectory() as temp:
        for key, producer, ref in [
            ("performance", analyze, OUT),
            ("numerical", panel, BASE / "analysis"),
            ("scalar", audit, BASE / "provenance"),
            ("figures", render, BASE / "figures"),
        ]:
            dest = Path(temp) / key
            producer(dest)
            report[key] = compare(dest, ref)
    return report


if __name__ == "__main__":
    report = replay()
    if len(sys.argv) > 1:
        save(Path(sys.argv[1]), report)
    print(report)
