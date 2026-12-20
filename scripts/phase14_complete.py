"""Amendment 01. Offline performance analysis and verification after the pause.

python -m scripts.phase14_complete analyze [new_directory]
python -m scripts.phase14_complete verify
The original checkpoint manifest and all frozen implementations stay immutable.
"""

from argparse import ArgumentParser
import csv
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.phase14_common import BASE, ROOT, VERSIONS, read, require, save, sha
from scripts.phase14_figures import plt, table
from scripts.phase14_latency import stats
from scripts.phase14_resume import CHECKPOINT, DIGEST, MANIFEST, P, RESUME, checkpoint, inspect
from scripts.phase14_verify import inventory

OUT = P / "analysis"
FINAL = BASE / "completion_manifest.json"
COLUMNS = ["ratio", "lower", "upper", "p", "loo_low", "loo_high"]
BLOCKS = {
    "full": tuple(range(12)),
    "omit_05": tuple(j for j in range(12) if j != 4),
    "before_pause": tuple(range(5)),
    "after_pause": tuple(range(5, 12)),
}


def audit(plan):
    records = inspect(plan, 36)
    run = read(RESUME)
    amendment = read(P / "amendment_01.json")
    require(
        run["previous"] == records[:15] and run["checkpoint"] == CHECKPOINT == amendment["checkpoint"],
        "checkpoint or prefix changed",
    )
    require(run["remaining"] == plan["schedule"][15:] == amendment["remaining"], "resumption order")
    require(
        sha(ROOT / "scripts/phase14_resume.py") == run["source"] == amendment["resume_sha256"],
        "resume source",
    )
    require(amendment["manifest_sha256"] == DIGEST, "checkpoint digest")
    require(
        all(r["git"] == run["revision"] and r["launch"] for r in records[15:]),
        "resumption process provenance",
    )
    require(
        {d for d in P.glob("*/session*") if d.is_dir()}
        == {P / v / f"session{j:02d}" for j, v in plan["schedule"]},
        "unexpected sessions",
    )
    for r in records:
        require(r["timed"] == 288 and r["warmups"] == 96, "attempt count")
    t1 = datetime.fromisoformat(records[14]["end"])
    t2 = datetime.fromisoformat(records[15]["launch"]["start"])
    return dict(
        sessions=records,
        interruption_seconds=(t2 - t1).total_seconds(),
        launcher_successes=sum(r["launch"] is not None for r in records),
        unknown_launcher_status=["05-2026.3.1"],
        checkpoint_sha256=DIGEST,
        totals={k: sum(r[k] for r in records) for k in ("timed", "warmups", "wrong", "rejected")},
        resumed={k: sum(r[k] for r in records[15:]) for k in ("timed", "warmups", "wrong", "rejected")},
    )


def csv_json(out, name, rows):
    save(out / (name + ".json"), rows)
    with (out / (name + ".csv")).open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(plan):
    """One median per query and method, retaining every attempted latency."""
    absolute = []
    session_queries = []
    effects = {}
    for v in VERSIONS:
        times = {m: [] for m in plan["methods"]}
        attempts = {m: [] for m in plan["methods"]}
        for j in range(1, 13):
            for q in plan["queries"]:
                qid = q["query_id"]
                rows = read(P / v / f"session{j:02d}" / (qid + ".json"))["observations"]
                for m in plan["methods"]:
                    obs = [r for r in rows if r["method"] == m]
                    attempts[m].extend(obs)
                    median = float(np.median([r["elapsed_ns"] for r in obs if r["block"] >= 0])) / 1e6
                    times[m].append(median)
                    session_queries.append(
                        dict(
                            version=v,
                            session=j,
                            query=qid,
                            method=m,
                            median_attempt_ms=median,
                            valid=all(x["correct"] and x["accepted"] for x in obs),
                        )
                    )
        eligible = {}
        for m, rows in attempts.items():
            warm = [x for x in rows if x["block"] < 0]
            timed = [x for x in rows if x["block"] >= 0]
            eligible[m] = all(x["correct"] and x["accepted"] for x in rows)
            absolute.append(
                dict(
                    version=v,
                    method=m,
                    timed=len(timed),
                    warmups=len(warm),
                    rejected=sum(not x["accepted"] for x in timed),
                    wrong=sum(x["accepted"] and not x["correct"] for x in timed),
                    warmup_rejected=sum(not x["accepted"] for x in warm),
                    warmup_wrong=sum(x["accepted"] and not x["correct"] for x in warm),
                    median_ms=float(np.median(times[m])),
                    p95_ms=float(np.percentile([x["elapsed_ns"] for x in timed], 95)) / 1e6,
                )
            )
        for m in plan["methods"][1:]:
            key = (v, m + "/fp32")
            effects[key] = None
            if eligible[m] and eligible["fp32"]:
                delta = np.log(np.array(times[m]) / times["fp32"]).reshape(12, 8)
                effects[key] = delta.mean(axis=1)
    for a, b in combinations(VERSIONS, 2):
        x, y = effects[a, "int32/fp32"], effects[b, "int32/fp32"]
        effects[a + "/" + b, "interaction"] = None if x is None or y is None else x - y
    return absolute, session_queries, effects


def contrasts(plan, effects):
    full = []
    sensitivity = []
    for (v, method), x in effects.items():
        row = dict(version=v, contrast=method, eligible=x is not None)
        for label, idx in BLOCKS.items():
            if label != "full" and method not in ("int32/fp32", "interaction"):
                continue
            result = stats(x[list(idx)], plan) if x is not None else dict.fromkeys(COLUMNS, None)
            if label == "full":
                full.append(dict(**row, **result))
            if method in ("int32/fp32", "interaction"):
                sensitivity.append(dict(**row, subset=label, sessions=len(idx), **result))
    return full, sensitivity


def plot(out, rows):
    fig, ax = plt.subplots(figsize=(7.2, 3.1), layout="constrained")
    ax.axvline(1, ls="--", lw=1, color="#51606f")
    ax.axvline(1.10, ls=":", lw=1.2, color="#ba640c")
    for j, v in enumerate(VERSIONS):
        r = next(r for r in rows if r["version"] == v and r["contrast"] == "int32/fp32")
        if r["eligible"]:
            ax.plot([r["lower"], r["upper"]], [j, j], lw=2, color="#116089")
            ax.plot(r["ratio"], j, "o", color="#116089")
            label = f"{r['ratio']:.3f}  [{r['lower']:.3f}, {r['upper']:.3f}]"
        else:
            label = "Not estimable"
        ax.text(1.02, j, label, transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(3), VERSIONS)
    ax.set_ylim(2.55, -0.55)
    ax.set_xlabel("Checked INT32 / FP32 latency ratio  ·  95% session bootstrap intervals")
    ax.set_title(
        "SIFT1M   /   12 sessions per release   /   8 reused queries", loc="left", weight="bold"
    )
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / f"P14-5.{ext}", dpi=175, bbox_inches="tight")
    plt.close(fig)


def analyze(out):
    plan = checkpoint()
    evidence = audit(plan)
    absolute, queries, effects = summarize(plan)
    rows, sensitivity = contrasts(plan, effects)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "verification.json", evidence)
    save(out / "P14-8.json", rows)
    table(rows, 8, out)
    csv_json(out, "absolute", absolute)
    csv_json(out, "session_query_medians", queries)
    csv_json(out, "interruption_sensitivity", sensitivity)
    save(
        out / "paired_logs.json",
        {v: x.tolist() for (v, m), x in effects.items() if m == "int32/fp32" and x is not None},
    )
    plot(out, rows)
    print(evidence["totals"])
    for row in rows:
        if row["contrast"] in ("int32/fp32", "interaction"):
            print(row)


def seal(create=False):
    """New cumulative inventory also binds the old manifest and archived SIFT vectors."""
    plan = checkpoint()
    entries = inventory()
    entries.pop(FINAL.relative_to(ROOT).as_posix(), None)
    entries[MANIFEST.relative_to(ROOT).as_posix()] = DIGEST
    entries.update({q["path"]: q["sha256"] for q in plan["queries"]})
    require(read(MANIFEST)["file_sha256"].items() <= entries.items(), "checkpoint lost")
    require(read(OUT / "verification.json") == audit(plan), "recorded audit mismatch")
    if create:
        save(FINAL, dict(algorithm="SHA-256", checkpoint=CHECKPOINT, file_sha256=entries))
    require(read(FINAL)["file_sha256"] == entries, "cumulative inventory mismatch")
    print(len(entries), "verified files", sha(FINAL))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("analyze", "seal", "verify"))
    parser.add_argument("out", type=Path, nargs="?", default=OUT)
    args = parser.parse_args()
    if args.mode == "analyze":
        analyze(args.out)
    else:
        seal(args.mode == "seal")
