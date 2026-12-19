"""Single fresh process. Executables stay local to this process."""

import sys
import warnings
from pathlib import Path
import numpy as np
import openvino as ov
from scripts.phase14_common import (
    ROOT,
    BASE,
    NAMES,
    read,
    save,
    now,
    require,
    sha,
    config,
    prepare,
    placement,
    reference,
    source,
    hashes,
)
from scripts.phase14_environment import environment, modules, portable, power_ok, power
from scripts.phase14_freeze import frozen
from scripts.probe_topk_numerical_path import cases, build_model


def ops(model):
    result = []
    for op in model.get_ordered_ops():
        result.append(
            dict(
                op=op.get_type_name(),
                name=op.get_friendly_name(),
                attributes={k: str(v) for k, v in op.get_attributes().items()},
                ports=[[str(o.get_element_type()), str(o.partial_shape)] for o in op.outputs()],
            )
        )
    return result


def compile_pair(core, build, cfg, folder):
    record = dict(request=cfg, start=now())
    executables = {}
    try:
        model = build()
    except Exception as e:
        record["construction_error"] = portable(repr(e))
        return record, executables
    if folder:
        folder.mkdir(parents=True)
        ov.serialize(model, folder / "model.xml")
        record["ops"] = ops(model)
    for backend in ("NPU", "CPU"):
        r = record[backend] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                exe = core.compile_model(model, backend, cfg if backend == "NPU" else {})
            except Exception as e:
                r["compile_error"] = portable(repr(e))
            else:
                r["devices"] = placement(exe, backend)
                executables[backend] = exe
                if backend == "NPU":
                    props = r["properties"] = {}
                    for key in (
                        "NPU_COMPILER_TYPE",
                        "NPU_COMPILER_VERSION",
                        "LOADED_FROM_CACHE",
                        "NPU_PLATFORM",
                        "INFERENCE_PRECISION_HINT",
                        "EXECUTION_MODE_HINT",
                        "NPU_COMPILATION_MODE_PARAMS",
                        "SUPPORTED_PROPERTIES",
                    ):
                        try:
                            props[key] = portable(exe.get_property(key))
                        except Exception as e:
                            props[key] = "Unavailable " + portable(repr(e))
                    if folder:
                        try:
                            runtime = exe.get_runtime_model()
                            ov.serialize(runtime, folder / "runtime.xml")
                            r["runtime_ops"] = ops(runtime)
                        except Exception as e:
                            r["runtime_error"] = portable(repr(e))
            r["warnings"] = [portable(w.message) for w in caught]
    if folder:
        record["exports"] = (
            hashes(folder.glob("*"))
            if folder.is_relative_to(BASE)
            else {f.name: sha(f) for f in folder.glob("*")}
        )
    record["end"] = now()
    return record, executables


def capture(exes, data, key, arrays, repeats):
    runs = []
    for device in ("CPU", "NPU"):
        if device not in exes:
            continue
        req = None
        for rep in range(repeats if device == "NPU" else 1):
            tag = f"{key}_{device}{rep}"
            row = dict(device=device, repeat=rep, key=tag, start=now())
            runs.append(row)
            try:
                if req is None:
                    req = exes[device].create_infer_request()
                req.infer({0: data})
                for j, suffix in enumerate(["values", "ids"]):
                    arr = req.get_output_tensor(j).data.copy()
                    arrays[tag + "_" + suffix] = arr
                    row[suffix] = dict(dtype=str(arr.dtype), shape=list(arr.shape))
            except Exception as e:
                row["runtime_error"] = portable(repr(e))
            row["end"] = now()
    return runs


def panel(core, p, out, graphs, s, log):
    cache = {}
    for case in p["inputs"]:
        a = np.load(ROOT / case["path"], allow_pickle=False)
        n, k, w = case["n"], case["k"], case["w"]
        require(a.shape == (n,), case["id"])
        t = reference(a, k)
        arrays = dict(expected_ids=t, expected_values=a[t], expected_codes=source(a, "int32")[t])
        item = dict(case=case, configs={})
        for name in NAMES:
            data, build = prepare(a, name, k, w)
            sig = f"{name}_{n}_{k}_{w}"
            if sig not in cache:
                folder = graphs / sig if (s == "1" and (n, k, w) == (257, 10, 128)) else None
                log["graphs"][sig], cache[sig] = compile_pair(core, build, config(name), folder)
            item["configs"][name] = dict(
                graph=sig,
                input_shape=list(data.shape),
                runs=capture(cache[sig], data, name, arrays, p["repeats"]),
            )
        with (out / (case["id"] + ".npz")).open("xb") as f:
            np.savez_compressed(f, **arrays)
        save(out / (case["id"] + ".json"), item)
    return cache


def adjacent(core, p, out, graphs, s, log):
    cache = {}
    for label, data, k, kind, stable in cases("adjacent"):
        original = next(path for path in p["adjacent_inputs"] if label in path)
        require(
            np.load(ROOT / original).tobytes() == data.tobytes() and data.shape == (63487, 2),
            "pair drift",
        )

        def build(data=data, k=k, kind=kind, stable=stable):
            return build_model(data.shape, k, data.dtype, kind, stable)

        log["graphs"][kind], cache[kind] = compile_pair(core, build, config(s), graphs / kind)
        arrays = dict(pairs=data)
        runs = capture(cache[kind], data, kind, arrays, 1)
        with (out / (kind + ".npz")).open("xb") as f:
            np.savez_compressed(f, **arrays)
        save(out / (kind + ".json"), dict(input=original, runs=runs))
    return cache


def run(version, s, destination):
    p = frozen()
    require([version, s] in p["schedule"], "Unscheduled")
    kind = "numerical" if s.isdigit() else "adjacent"
    out = destination / kind / version / s
    out.mkdir(parents=True)
    core, env = environment(version)
    prior = read(BASE / "environment" / version / "preflight.json")
    for key in ["build", "location", "packages", "npu", "cpu", "plugins", "windows"]:
        require(env[key] == prior[key], "Drift " + key)
    save(out / "start.json", env)
    log = dict(version=version, session=s, graphs={}, freeze=sha(BASE / "freeze.json"))
    graphs = destination / "graph_diagnostics" / version / s
    cache = (panel if s.isdigit() else adjacent)(core, p, out, graphs, s, log)
    log.update(end=now(), power=power(), loaded=modules(version), signatures=len(cache))
    save(out / "session.json", log)
    require(power_ok(log["power"]), "End power condition")
    for path, digest in log["loaded"].items():
        if path.endswith(("npu_plugin.dll", "npu_compiler.dll", "openvino.dll")):
            require(prior["after_compile"].get(path) == digest, "Loaded component drift")
    print(version, s, len(cache), log["end"])


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve())
