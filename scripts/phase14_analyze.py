"""Offline replay from raw arrays. The historical identifier axis is restored explicitly."""

from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
from scripts.phase14_common import (
    BASE,
    OLD,
    ROOT,
    VERSIONS,
    NAMES,
    FIELDS,
    read,
    save,
    require,
    check,
    source,
    reference,
)
from scripts.phase14_metrics import fingerprint, status, transitions, cross, adjacent_masks, regions
from scripts.phase14_freeze import frozen

ALL = ["P13", *VERSIONS]
PAIRS = [("P13", v) for v in VERSIONS] + [
    (a, b) for j, a in enumerate(VERSIONS) for b in VERSIONS[j + 1 :]
]
PRIMARY = ["membership", "values", "stable", "complete"]


def panel(p, dest, tables):
    calls = defaultdict(list)
    unsupported = set()
    raw = defaultdict(set)
    details = []
    settings = []
    for version in ALL:
        old = version == "P13"
        for session in (1, 2, 3):
            folder = (
                OLD / "numerical" / f"session{session:02}"
                if old
                else BASE / "numerical" / version / str(session)
            )
            if old:
                history = read(folder / "results.json")["cases"]
            elif not (folder / "session.json").exists():
                continue
            else:
                graphs = read(folder / "session.json")["graphs"]
                for sig, g in graphs.items():
                    settings.append(
                        dict(
                            version=version,
                            session=session,
                            config=sig.split("_")[0],
                            signature=sig,
                            compiled="devices" in g.get("NPU", {}),
                        )
                    )
            for pos, c in enumerate(p["inputs"]):
                cid, k = c["id"], c["k"]
                a = np.load(ROOT / c["path"])
                t = reference(a, k)
                if old:
                    require(history[pos]["id"] == cid, "historical order")
                    entries = history[pos]["configurations"]
                else:
                    if not (folder / (cid + ".json")).exists():
                        continue
                    meta = read(folder / (cid + ".json"))
                    require(meta["case"] == c, "manifest")
                    entries = meta["configs"]
                    with np.load(folder / (cid + ".npz")) as z:
                        arrays = dict(z)
                    for key, val in [
                        ("expected_ids", t),
                        ("expected_values", a[t]),
                        ("expected_codes", source(a, "int32")[t]),
                    ]:
                        require(fingerprint(arrays[key]) == fingerprint(val), "oracle")
                for n, e in entries.items():
                    key = (version, n, cid)
                    if not old and "devices" not in graphs[e["graph"]].get("NPU", {}):
                        unsupported.add(key)
                    for run in e["runs"]:
                        dev = run["backend" if old else "device"]
                        j = run["repeat"]
                        if "runtime_error" in run:
                            details.append(
                                dict(
                                    version=version,
                                    config=n,
                                    id=cid,
                                    session=session,
                                    repeat=j,
                                    device=dev,
                                    error=run["runtime_error"],
                                )
                            )
                            continue
                        if old:
                            with np.load(ROOT / run["raw"]) as z:
                                v, i = z["values"], z["ids"][None, :, :]
                        else:
                            v, i = [arrays[run["key"] + "_" + q] for q in ("values", "ids")]
                        checks = check(a, n, k, v, i)
                        r = dict(
                            version=version,
                            config=n,
                            id=cid,
                            session=session,
                            repeat=j,
                            device=dev,
                            **checks,
                        )
                        details.append(r)
                        calls[key + (dev,)].append(r)
                        if dev == "NPU":
                            raw[key].add((fingerprint(i), fingerprint(v)))
                            if c["family"] == "cross_tile_boundary" and checks["structure"]:
                                r.update(
                                    cross(a, k, i.ravel()),
                                    ids=i.ravel().tolist(),
                                    values_raw=v.ravel().tolist(),
                                    w=c["w"],
                                    k=k,
                                    expected=t.tolist(),
                                )
    save(dest / "calls.json", details)
    ids = [c["id"] for c in p["inputs"]]

    def states(v, n, f):
        return {i: status(calls[v, n, i, "NPU"], f, (v, n, i) in unsupported) for i in ids}

    comparisons = []
    for n in NAMES:
        for v in ALL:
            by_input = [calls[v, n, i, "NPU"] for i in ids]
            rows = sum(by_input, [])
            cpu = sum([calls[v, n, i, "CPU"] for i in ids], [])
            st = list(states(v, n, "complete").values())
            base = dict(version=v, config=n)
            tables[2].append(
                dict(
                    **base,
                    calls=len(rows),
                    **{f: sum(not r[f] for r in rows) for f in FIELDS},
                    failures=st.count("F"),
                    varying=sum(len(raw[v, n, i]) > 1 for i in ids),
                    cpu=len(cpu),
                    cpu_fail=sum(not r["complete"] for r in cpu),
                )
            )
            comp = [r for r in settings if r["version"] == v and r["config"] == n]
            if v != "P13":
                tables[7].append(
                    dict(
                        **base,
                        planned=324,
                        done=len(rows),
                        valid_inputs=sum(
                            len(rs) == 6 and all(r["structure"] for r in rs) for rs in by_input
                        ),
                        compiled=sum(r["compiled"] for r in comp),
                        compile_fail=sum(not r["compiled"] for r in comp),
                        unsupported=st.count("unsupported"),
                        missing=st.count("missing"),
                        inconsistent=st.count("inconsistent"),
                        runtime_errors=sum(
                            "error" in r
                            and r["version"] == v
                            and r["config"] == n
                            and r["device"] == "NPU"
                            for r in details
                        ),
                    )
                )
            for c in p["inputs"]:
                if c["family"] != "cross_tile_boundary":
                    continue
                x = calls[v, n, c["id"], "NPU"]
                good = [r for r in x if r["structure"]]
                tables[4].append(
                    dict(
                        **base,
                        W=c["w"],
                        K=c["k"],
                        calls=len(x),
                        **{f: sum(not r[f] for r in x) for f in PRIMARY},
                        sorted_wrong=sum(r["returned_sorted"] and not r["complete"] for r in x),
                        malformed=len(x) - len(good),
                        hits=sum(r["hits"] for r in good),
                        omitted=sum(r["omitted"] for r in good),
                        slots=len(good) * c["k"],
                        overlap=np.mean([r["overlap"] for r in good]).item() if good else None,
                    )
                )
        for a, b in PAIRS:
            for f in PRIMARY:
                d = transitions(states(a, n, f), states(b, n, f))
                base = dict(ref=a, other=b, config=n, metric=f)
                tables[3].append(
                    dict(**base, **{z: len(d[z]) for z in ("PP", "PF", "FP", "FF", "unpaired")})
                )
                eligible = [
                    i
                    for i in ids
                    if i not in d["unpaired"] and len(raw[a, n, i]) == len(raw[b, n, i]) == 1
                ]
                changed = [
                    [i for i in eligible if next(iter(raw[a, n, i]))[j] != next(iter(raw[b, n, i]))[j]]
                    for j in (0, 1)
                ]
                different = sorted(set(sum(changed, [])))
                same = sorted(set(different) & set(d["PP"] + d["FF"]))
                tables[6].append(
                    dict(
                        **base,
                        intersection=len(d["FF"]),
                        union=len(d["union"]),
                        J=d["jaccard"],
                        both_empty=d["both_empty"],
                        raw_pairs=len(eligible),
                        ids=len(changed[0]),
                        values=len(changed[1]),
                        either=len(different),
                        same_class=len(same),
                    )
                )
                comparisons.append(
                    dict(
                        **base,
                        **d,
                        ids_changed=changed[0],
                        values_changed=changed[1],
                        same_class_changed=same,
                    )
                )
    save(dest / "paired.json", comparisons)


def adjacent(p, dest, tables):
    failures = {}
    outputs = {}
    diff = []
    for mode in ["default", "topk"]:
        for kind in ["direct", "promote"]:
            for version in ALL:
                historical = version == "P13"
                if historical:
                    folder = (
                        OLD
                        / "numerical"
                        / ("adjacent_default" if mode == "default" else "adjacent_protected")
                        / (
                            "all_finite_adjacent_f16"
                            if kind == "direct"
                            else "all_finite_adjacent_promoted"
                        )
                    )
                    a = np.load(folder / "input.npy")
                else:
                    folder = BASE / "adjacent" / version / mode
                    if not (folder / (kind + ".npz")).exists():
                        continue
                    with np.load(folder / (kind + ".npz")) as z:
                        arrays = dict(z)
                    a = arrays["pairs"]
                require(
                    a.tobytes() == np.load(ROOT / next(iter(p["adjacent_inputs"]))).tobytes(),
                    "pair input",
                )
                cuts = {"all": np.ones(len(a), bool), **regions(a)}
                by_device = {}
                for dev in ["CPU", "NPU"]:
                    if historical:
                        with np.load(folder / (dev + "_0.npz")) as z:
                            v, i = z["output0"], z["output1"]
                    else:
                        tag = kind + "_" + dev + "0_"
                        if tag + "ids" not in arrays:
                            continue
                        v, i = arrays[tag + "values"], arrays[tag + "ids"]
                    masks = adjacent_masks(a, v, i)
                    by_device[dev] = masks
                    failures["/".join([version, mode, kind, dev])] = {
                        f: np.flatnonzero(m).tolist() for f, m in masks.items()
                    }
                    if dev == "NPU":
                        outputs[version] = (masks, i, v)
                for region, cut in cuts.items():
                    tables[5].append(
                        dict(
                            version=version,
                            mode=mode,
                            kind=kind,
                            region=region,
                            rows=int(cut.sum()),
                            **{
                                f: int((by_device["NPU"][f] & cut).sum()) if "NPU" in by_device else None
                                for f in PRIMARY
                            },
                            cpu_fail=int((by_device["CPU"]["complete"] & cut).sum())
                            if "CPU" in by_device
                            else None,
                        )
                    )
            for left, r in PAIRS:
                if left not in outputs or r not in outputs:
                    continue
                x, y = outputs[left], outputs[r]
                diff.append(
                    dict(
                        ref=left,
                        other=r,
                        mode=mode,
                        kind=kind,
                        **{f: np.flatnonzero(x[0][f] != y[0][f]).tolist() for f in PRIMARY},
                        ids_changed=fingerprint(x[1]) != fingerprint(y[1]),
                        values_changed=fingerprint(x[2]) != fingerprint(y[2]),
                    )
                )
            outputs.clear()
    save(dest / "adjacent_failures.json", failures)
    save(dest / "adjacent_changes.json", diff)


def analyze(dest):
    p = frozen()
    dest.mkdir(parents=True)
    tables = {i: [] for i in range(1, 8)}
    for v in VERSIONS:
        e = read(BASE / "environment" / v / "preflight.json")
        tables[1].append(
            dict(
                version=v,
                build=e["build"].split("-")[1],
                python=e["python"].split()[0],
                numpy=e["packages"]["numpy"],
                windows=e["windows"],
                cpu="255H",
                npu="3720",
                driver=e["npu"]["NPU_DRIVER_VERSION"],
                core=e["npu"]["NPU_COMPILER_VERSION"],
                compiled=e["smoke"]["fp16_NPU"]["NPU_COMPILER_VERSION"],
            )
        )
    panel(p, dest, tables)
    adjacent(p, dest, tables)
    for j, rows in tables.items():
        save(dest / f"P14-{j}.json", rows)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "analysis")
