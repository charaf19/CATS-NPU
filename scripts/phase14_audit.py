"""Second scoring route using scalar stable ordering from the original probe."""

import hashlib
from collections import Counter
from xml.etree import ElementTree as ET
import numpy as np
from scripts.phase14_common import (
    BASE,
    ROOT,
    OLD,
    read,
    save,
    require,
    verify,
    sha,
    source,
    VERSIONS,
    NAMES,
)
from scripts.phase14_freeze import frozen
from scripts.probe_topk_numerical_path import check_output


def graph_summary(xml):
    # Preserve operation, port types, shapes, attributes, layer IDs, order and edges.
    tree = ET.parse(xml)
    layers = tree.find("layers")
    for node in layers.iter():
        for key in ("name", "names", "friendly_name"):
            node.attrib.pop(key, None)
    canonical = "".join(
        ET.canonicalize(ET.tostring(tree.find(tag)), strip_text=True) for tag in ("layers", "edges")
    )
    return dict(
        xml=sha(xml),
        binary=sha(xml.with_suffix(".bin")),
        normalized=hashlib.sha256(canonical.encode()).hexdigest(),
        ops=[layer.get("type") for layer in layers],
    )


def graphs(out):
    records = {}
    for v in VERSIONS:
        for path in sorted((BASE / "graph_diagnostics" / v).rglob("*.xml")):
            key = path.relative_to(BASE / "graph_diagnostics" / v).as_posix()
            records.setdefault(key, {})[v] = graph_summary(path)
    summary = {}
    for key, r in records.items():
        summary[key] = {k: len({d[k] for d in r.values()}) for k in ("xml", "binary", "normalized")}
    save(out / "graph_comparison.json", dict(unique_hashes=summary, models=records))


def audit(out):
    p = frozen()
    log = read(BASE / "execution_log.json")
    require(
        [[r["version"], r["session"]] for r in log] == p["schedule"]
        and all(r["exit"] == 0 for r in log),
        "schedule",
    )
    initial = read(BASE / "analysis/calls.json")
    failures = read(BASE / "analysis/adjacent_failures.json")
    names = dict(
        structure="valid_ids",
        membership="membership",
        values="value_match",
        stable="stable_ids_match",
        source_sorted="source_value_sorted",
        complete="passed",
    )
    records = {
        (r["version"], r["session"], r["id"], r["config"], r["device"], r["repeat"]): r for r in initial
    }
    require(len(records) == len(initial), "duplicate call")
    count = Counter()
    props = Counter()
    processes = []
    for v, s in p["schedule"]:
        panel = s.isdigit()
        folder = BASE / ("numerical" if panel else "adjacent") / v / s
        start = read(folder / "start.json")
        session = read(folder / "session.json")
        require(session["freeze"] == sha(BASE / "freeze.json"), "wrong lock")
        require(session["power"]["ac_connected"] and not session["power"]["battery_saver"], "power")
        pre = read(BASE / "environment" / v / "preflight.json")
        require(pre["packages"] == start["packages"], "package drift")
        require(
            any(
                k.endswith("openvino_intel_npu_compiler.dll") and pre["after_compile"].get(k) == h
                for k, h in session["loaded"].items()
            ),
            "compiler provenance",
        )
        processes.append([v, s, start["pid"], start["utc"], session["end"], start["git"]])
        require(len(session["graphs"]) == (162 if panel else 2), "graph count")
        for g in session["graphs"].values():
            verify(g.get("exports", {}))
            for d in ("CPU", "NPU"):
                require(g[d]["devices"] == [d], "placement")
                count[d + "_compiled"] += 1
                count["warnings"] += len(g[d]["warnings"])
            pr = g["NPU"]["properties"]
            require(
                pr["NPU_COMPILER_TYPE"] == "CompilerType.PLUGIN" and pr["LOADED_FROM_CACHE"] == "False",
                "backend",
            )
            props[v + "/" + pr["NPU_COMPILER_VERSION"]] += 1
        if panel:
            for c in p["inputs"]:
                a = np.load(ROOT / c["path"])
                k = c["k"]
                with np.load(folder / (c["id"] + ".npz")) as z:
                    for n in NAMES:
                        x = source(a, n)
                        for d, j in [("CPU", 0), ("NPU", 0), ("NPU", 1)]:
                            record = records[v, int(s), c["id"], n, d, j]
                            val, idx = [z[f"{n}_{d}{j}_{q}"] for q in ("values", "ids")]
                            require(val.shape == (1, k) and idx.shape == (1, 1, k), "shape")
                            scalar = check_output(x[None, :], val, idx, k, True)[0]
                            require(np.array_equal(scalar["expected_ids"], z["expected_ids"]), "rank")
                            ordered = all(
                                u >= w
                                for u, w in zip(val[0, :-1].tolist(), val[0, 1:].tolist(), strict=True)
                            )
                            require(ordered == record["returned_sorted"], "order")
                            for f, alias in names.items():
                                expected = scalar[alias] and (ordered or f != "complete")
                                require(record[f] == expected, str(record))
                            count["panel_" + d] += 1
        else:
            for kind in ["direct", "promote"]:
                with np.load(folder / (kind + ".npz")) as z:
                    for d in ["CPU", "NPU"]:
                        val, idx = [z[f"{kind}_{d}0_{q}"] for q in ("values", "ids")]
                        scalar = check_output(z["pairs"], val, idx, 1, True)
                        for f, failed in failures[f"{v}/{s}/{kind}/{d}"].items():
                            require(
                                failed == [j for j, r in enumerate(scalar) if not r[names[f]]],
                                "row disagreement",
                            )
                        count["adjacent_" + d] += len(scalar)
    historical = read(OLD / "analysis/table2_numerical_correctness.json")
    for r in read(BASE / "analysis/P14-2.json"):
        if r["version"] == "P13":
            q = next(t for t in historical if t["configuration"] == r["config"])
            require(
                [r[k] for k in ("membership", "values", "stable", "complete")]
                == [
                    q[k + "_failures"]
                    for k in ("membership", "value", "stable_sequence", "complete_contract")
                ],
                "historical",
            )
    graphs(out)
    save(
        out / "scalar_verification.json",
        dict(verified=dict(count), compiled_versions=props, processes=processes),
    )
    print(count, props)


if __name__ == "__main__":
    audit(BASE / "provenance")
