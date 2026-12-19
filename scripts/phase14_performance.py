"""Separately frozen extension. Each measurement runs in a new interpreter."""

import itertools
from pathlib import Path
import os
import subprocess
import sys
import time
import numpy as np
from scripts.phase13_common import git, runners, measure, power
from scripts.phase14_common import (
    BASE,
    OLD,
    ROOT,
    VERSIONS,
    read,
    save,
    sha,
    require,
    reference,
    now,
    verify,
    hashes,
)
from scripts.phase14_environment import environment, modules, power_ok
from scripts.phase14_freeze import frozen

P = BASE / "performance"
PLAN = P / "protocol.json"
LOCK = P / "freeze.json"


def design():
    old = read(OLD / "protocol.json")
    panel = [x for x in read(OLD / "inputs/manifest.json")["scores"] if x["dataset"] == "sift"]
    require(
        [x["query_id"] for x in panel] == old["query_selection"]["sift"]["selected_ids"], "query panel"
    )
    schedule = [
        (j + 1, v) for j, order in enumerate(list(itertools.permutations(VERSIONS)) * 2) for v in order
    ]
    files = [
        ROOT / f
        for f in [
            "scripts/phase14_performance.py",
            "scripts/phase14_latency.py",
            "scripts/evaluate_precision_repair.py",
            "docs/PHASE14_PERFORMANCE_PROTOCOL.md",
        ]
    ]
    files.extend(P.glob("*/control_smoke.json"))
    files.extend([P / "controls.json", BASE / "freeze.json", OLD / "protocol.json"])
    save(
        PLAN,
        dict(
            schedule=schedule,
            queries=panel,
            methods=old["methods"],
            k=10,
            w=256,
            n=1000000,
            seed_base=1300000,
            repetitions=6,
            warmups=2,
            idle=10,
            bootstrap=50000,
            seed=141414,
            files=hashes(files),
        ),
    )


def validate():
    frozen()
    lock = read(LOCK)
    require(sha(PLAN) == lock["protocol_sha256"], "protocol")
    plan = read(PLAN)
    verify(plan["files"])
    verify({r["path"]: r["sha256"] for r in plan["queries"]})
    return plan


def freeze():
    require(not git("status", "--porcelain"), "commit first")
    require(not list(P.glob("*/session*")), "existing timed data")
    save(LOCK, dict(utc=now(), commit=git("rev-parse", "HEAD"), protocol_sha256=sha(PLAN)))
    validate()


def session(j, v):
    import torch

    plan = validate()
    out = P / v / f"session{j:02d}"
    out.mkdir()
    _, env = environment(v)
    pre = read(P / v / "control_smoke.json")
    require(
        env["packages"] == pre["environment"]["packages"]
        and env["build"] == pre["environment"]["build"],
        "packages",
    )
    require(
        torch.cuda.is_available()
        and torch.cuda.get_device_name() == pre["cuda"]
        and torch.__version__ == pre["torch"],
        "CUDA",
    )
    native = read(OLD / "provenance/native_library.json")
    require(sha(ROOT / native["original_path"]) == native["sha256"], "DLL")
    save(out / "start.json", env)
    rng = np.random.default_rng(plan["seed_base"] + j)
    queries = list(plan["queries"])
    rng.shuffle(queries)
    rr, placement, prep, errors = runners(plan["n"], plan["k"], plan["w"])
    if "cpp" in placement:
        placement["cpp"]["library"] = Path(placement["cpp"]["library"]).relative_to(ROOT).as_posix()
    save(
        out / "preparation.json",
        dict(
            placement=placement,
            ms=prep,
            errors=errors,
            modules=modules(v),
            torch_threads=torch.get_num_threads(),
            cuda=torch.cuda.get_device_name(),
        ),
    )
    require(not errors and set(rr) == set(plan["methods"]), "construction")
    for q in queries:
        a = np.ascontiguousarray(np.load(ROOT / q["path"], allow_pickle=False))
        expected = reference(a, plan["k"])
        base = list(plan["methods"])
        rng.shuffle(base)
        rows = []
        for block in range(-plan["warmups"], plan["repetitions"]):
            start = (block + j) % len(base)
            order = base if block < 0 else base[start:] + base[:start]
            if block >= 0 and j % 2:
                order = order[::-1]
            for pos, m in enumerate(order):
                obs = measure(rr[m], a, expected)
                rows.append(dict(block=block, position=pos, method=m, **obs))
        save(
            out / (q["query_id"] + ".json"), dict(query=q, expected=expected.tolist(), observations=rows)
        )
    state = power()
    save(out / "end.json", dict(utc=now(), power=state))
    require(power_ok(state), "power drift")


def run():
    plan = validate()
    logs = P / "logs"
    logs.mkdir()
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / ".cache-phase14/controls")]),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for j, v in plan["schedule"]:
        time.sleep(plan["idle"])
        label = f"{j:02d}-{v}"
        python = ROOT / f".venv-phase14-{v}/Scripts/python.exe"
        start = now()
        print(label, start, flush=True)
        with (logs / (label + ".txt")).open("x") as f:
            proc = subprocess.run(
                [str(python), "-m", "scripts.phase14_performance", str(j), v],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )
        save(logs / (label + ".json"), dict(start=start, end=now(), code=proc.returncode))
        require(not proc.returncode, "see " + label)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        session(int(sys.argv[1]), sys.argv[2])
    else:
        {"design": design, "freeze": freeze, "run": run}[sys.argv[1]]()
