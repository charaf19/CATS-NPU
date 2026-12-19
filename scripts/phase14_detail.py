"""Resolve generated output names, tabulate witness ranks and localize changed adjacent rows."""

import csv
import hashlib
import numpy as np
from xml.etree import ElementTree as ET
from scripts.phase14_common import BASE, VERSIONS, read, save, sha, require

if __name__ == "__main__":
    graph = read(BASE / "provenance/graph_comparison.json")
    normalized = {}
    for key in graph["models"]:
        digests = {}
        for v in VERSIONS:
            path = BASE / "graph_diagnostics" / v / key
            tree = ET.parse(path)
            for elem in tree.iter():
                for field in ("name", "names", "friendly_name", "output_names"):
                    elem.attrib.pop(field, None)
            data = ET.canonicalize(ET.tostring(tree.getroot()), strip_text=True)
            digests[v] = hashlib.sha256(data.encode()).hexdigest() + "/" + sha(path.with_suffix(".bin"))
        normalized[key] = digests
    print(
        "differences after name removal", [k for k, d in normalized.items() if len(set(d.values())) > 1]
    )
    save(BASE / "provenance/name_insensitive.json", normalized)
    b = BASE / "analysis"
    cases = read(b / "calls.json")
    rows = []
    for r in cases:
        if "ranks" not in r or r["session"] != 1 or r["repeat"] != 0:
            continue
        for pos, (t, i, val, rank) in enumerate(
            zip(r["expected"], r["ids"], r["values_raw"], r["ranks"], strict=True)
        ):
            rows.append(
                dict(
                    version=r["version"],
                    config=r["config"],
                    W=r["w"],
                    K=r["k"],
                    position=pos + 1,
                    expected=t,
                    observed=i,
                    value=val,
                    source_rank=rank,
                    overlap=r["overlap"],
                    loss=r["loss"],
                )
            )
    with (b / "cross_tile_positions.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(b / "witness.json", [r for r in rows if r["W"] == 128 and r["K"] == 10])
    changes = []
    for mode in ("default", "topk"):
        for kind in ("direct", "promote"):
            for v in VERSIONS:
                with np.load(BASE / "adjacent" / v / mode / (kind + ".npz")) as z:
                    a = z["pairs"]
                    y = z[kind + "_NPU0_values"]
                    i = z[kind + "_NPU0_ids"]
                    if v == VERSIONS[0]:
                        ref = y
                        ids = i
                    require(y.dtype == ref.dtype and i.dtype == ids.dtype, "type drift")
                    diff = np.any(y.view(np.uint8) != ref.view(np.uint8), axis=1)
                    changes.append(
                        dict(
                            version=v,
                            mode=mode,
                            kind=kind,
                            ids_changed=int((i != ids).sum()),
                            value_bits_changed=int(diff.sum()),
                            value_numeric_changed=int((y != ref).sum()),
                            edge_30719=dict(
                                pair_bits=a[30719].view(np.uint16).tolist(),
                                id=int(i[30719, 0]),
                                value=float(y[30719, 0]),
                            ),
                        )
                    )
    save(b / "adjacent_detail.json", changes)
    print(changes[:3])
