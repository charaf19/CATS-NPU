"""Resume exactly the unstarted suffix of the frozen performance experiment."""

from datetime import datetime
import os
import subprocess
import sys
import time

import numpy as np

from scripts.phase13_common import git, power
from scripts.phase14_common import BASE, ROOT, now, read, reference, require, save, sha, verify
from scripts.phase14_environment import power_ok
from scripts.phase14_performance import P, validate

CHECKPOINT = "f77c412963426a10844875313b9dc0087152c872"
MANIFEST = BASE / "artifact_manifest.json"
DIGEST = "6dadab19e64230f5572cc3f4d6eef454fd314f66ab0c7a6d069144b921e36041"
GAP = (5, "2026.3.1")
LOGS = P / "logs"
RESUME = P / "resume.json"


def checkpoint():
    require(sha(MANIFEST) == DIGEST, "checkpoint manifest")
    recorded = read(MANIFEST)["file_sha256"]
    verify(recorded)
    plan = validate()
    pause = read(P / "pause.json")
    prefix = [[r["session"], r["version"]] for r in pause["sessions"]]
    require(len(prefix) == 15 and prefix == plan["schedule"][:15], "checkpoint order")
    require(len(plan["schedule"]) == 36 and tuple(prefix[-1]) == GAP, "schedule")
    return plan


def launch_status(j, v):
    log = LOGS / f"{j:02d}-{v}.json"
    require(log.with_suffix(".txt").is_file(), "missing process output")
    if (j, v) == GAP:
        row = read(P / "pause.json")["sessions"][-1]
        require(
            not log.exists()
            and row["launcher_exit"] is None
            and row["end"] == read(P / v / "session05/end.json"),
            "changed checkpoint exit evidence",
        )
        return None
    record = read(log)
    require(record["code"] == 0, f"nonzero process exit {j} {v}")
    return record


def expected_order(plan, j):
    rng = np.random.default_rng(plan["seed_base"] + j)
    queries = plan["queries"].copy()
    rng.shuffle(queries)
    for q in queries:
        base = plan["methods"].copy()
        rng.shuffle(base)
        order = []
        for b in range(-plan["warmups"], plan["repetitions"]):
            for pos in range(len(base)):
                offset = pos if j % 2 == 0 else len(base) - 1 - pos
                idx = pos if b < 0 else (offset + b + j) % len(base)
                order.append((b, pos, base[idx]))
        yield q, order


def inspect_session(plan, j, v, truth):
    folder = P / v / f"session{j:02d}"
    start = read(folder / "start.json")
    end = read(folder / "end.json")
    pre = read(P / v / "control_smoke.json")
    prep = read(folder / "preparation.json")
    for key in (
        "packages",
        "build",
        "python",
        "windows",
        "cpu",
        "npu",
        "plugins",
        "location",
        "version",
    ):
        require(start[key] == pre["environment"][key], f"environment {key}")
    require(power_ok(start["power"]) and power_ok(end["power"]), "power")
    require(prep["placement"] == pre["placement"] and not prep["errors"], "placement")
    require(prep["modules"] == pre["loaded"] and prep["cuda"] == pre["cuda"], "loaded modules")
    require(prep["torch_threads"] == 16, "thread count")
    log = launch_status(j, v)
    require(start["utc"] < end["utc"], "session timestamps")
    if log:
        require(log["start"] <= start["utc"] < end["utc"] <= log["end"], "launcher timestamps")
    counts = {"timed": 0, "warmups": 0, "wrong": 0, "rejected": 0}
    for q, order in expected_order(plan, j):
        key = q["query_id"]
        rec = read(folder / (key + ".json"))
        require(rec["query"] == q and rec["expected"] == truth[key], "query or reference")
        obs = rec["observations"]
        require([(x["block"], x["position"], x["method"]) for x in obs] == order, "method sequence")
        for x in obs:
            require(
                x["elapsed_ns"] > 0 and x["correct"] == (x.get("indices") == truth[key]), "observation"
            )
            counts["timed" if x["block"] >= 0 else "warmups"] += 1
            counts["wrong"] += int(x["accepted"] and not x["correct"])
            counts["rejected"] += int(not x["accepted"])
    return dict(
        session=j,
        version=v,
        git=start["git"],
        pid=start["pid"],
        utc=start["utc"],
        end=end["utc"],
        launch=log,
        **counts,
    )


def inspect(plan, n):
    truth = {
        q["query_id"]: reference(np.load(ROOT / q["path"], allow_pickle=False), plan["k"]).tolist()
        for q in plan["queries"]
    }
    records = [inspect_session(plan, j, v, truth) for j, v in plan["schedule"][:n]]
    for before, after in zip(records, records[1:], strict=False):
        t1 = (before["launch"] or before)["end"]
        t2 = after["launch"]["start"] if after["launch"] else after["utc"]
        require(
            (datetime.fromisoformat(t2) - datetime.fromisoformat(t1)).total_seconds()
            >= plan["idle"] - 0.05,
            "session spacing",
        )
    return records


def pending(plan):
    remaining = plan["schedule"][15:]
    require(len(remaining) == 21 and len({tuple(x) for x in remaining}) == 21, "expected 21 sessions")
    for j, v in remaining:
        require(
            not (P / v / f"session{j:02d}").exists() and not list(LOGS.glob(f"{j:02d}-{v}.*")),
            f"existing evidence {j} {v}",
        )
    return remaining


def resume():
    plan = checkpoint()
    previous = inspect(plan, 15)
    remaining = pending(plan)
    require(not git("status", "--porcelain"), "commit amendment first")
    require(power_ok(power()), "power")
    save(
        RESUME,
        dict(
            utc=now(),
            revision=git("rev-parse", "HEAD"),
            checkpoint=CHECKPOINT,
            previous=previous,
            remaining=remaining,
            source=sha(__file__),
        ),
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / ".cache-phase14/controls")]),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for j, v in remaining:
        time.sleep(plan["idle"])
        label = f"{j:02d}-{v}"
        exe = ROOT / f".venv-phase14-{v}/Scripts/python.exe"
        start = now()
        print(label, start, flush=True)
        with (LOGS / (label + ".txt")).open("x") as f:
            proc = subprocess.run(
                [str(exe), "-m", "scripts.phase14_performance", str(j), v],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=ROOT,
            )
        save(LOGS / (label + ".json"), dict(start=start, end=now(), code=proc.returncode))
        require(not proc.returncode, "see " + label)


if __name__ == "__main__":
    if sys.argv[1:] == ["--run"]:
        resume()
    elif sys.argv[1:] == ["--check"]:
        p = checkpoint()
        print(len(inspect(p, 15)), "verified,", len(pending(p)), "unstarted")
    else:
        raise SystemExit("Use --check or --run")
