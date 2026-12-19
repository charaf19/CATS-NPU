"""Windows app-local runtime attestation and ordinary preflight."""

import os
import sys
import platform
import subprocess
from pathlib import Path
from importlib import metadata
import numpy as np
import psutil
import openvino as ov

from scripts.phase13_common import git, power
from scripts.phase14_common import (
    ROOT,
    BASE,
    NAMES,
    VERSIONS,
    config,
    prepare,
    placement,
    require,
    check,
    read,
    save,
    now,
    sha,
)


def relative(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def portable(value):
    return str(value).replace(str(ROOT), "$ROOT").replace(str(Path.home()), "$HOME")


def isolation(version, package, modules):
    prefix = ROOT / f".venv-phase14-{version}"
    require(Path(sys.prefix).resolve() == prefix and package.is_relative_to(prefix), "Wrong venv")
    for p in modules:
        driver = p.is_relative_to(
            Path(os.environ["SystemRoot"]) / "System32" / "DriverStore"
        ) and p.name.lower() in {
            "openvino_intel_npu_compiler_loader.dll",
            "openvino_intel_npu_compiler.dll",
            "npu_level_zero_umd.dll",
        }
        require(driver or p.is_relative_to(prefix), f"External OpenVINO module {p.name}")
    require(
        {"openvino.dll", "openvino_intel_npu_plugin.dll"} <= {p.name.lower() for p in modules},
        "Missing loaded runtime or plugin",
    )


def modules(version):
    paths = sorted(
        {
            Path(m.path).resolve()
            for m in psutil.Process().memory_maps()
            if (
                "openvino" in Path(m.path).name.lower()
                or Path(m.path).name.lower() == "npu_level_zero_umd.dll"
            )
            and m.path.lower().endswith((".dll", ".pyd"))
        }
    )
    isolation(version, Path(ov.__file__).resolve(), paths)
    return {(relative(p) if p.is_relative_to(ROOT) else p.as_posix()): sha(p) for p in paths}


def power_ok(p):
    return (
        p["ac_connected"]
        and not p["battery_saver"]
        and "381b4222-f694-41f0-9685-ff5bb260df2e" in p["power_plan"]
    )


def environment(version):
    require(version in VERSIONS and metadata.version("openvino") == version, "Wrong package")
    cache = ROOT / ".cache-phase14" / version / str(os.getpid()) / str(__import__("time").time_ns())
    cache.mkdir(parents=True)
    for key in ["TEMP", "TMP", "XDG_CACHE_HOME"]:
        os.environ[key] = str(cache)
    core = ov.Core()
    devices = core.available_devices
    require("NPU" in devices and "CPU" in devices, "Missing physical target")
    npu = {
        key: str(core.get_property("NPU", key))
        for key in [
            "FULL_DEVICE_NAME",
            "DEVICE_ARCHITECTURE",
            "NPU_DRIVER_VERSION",
            "NPU_COMPILER_VERSION",
        ]
    }
    cpu = core.get_property("CPU", "FULL_DEVICE_NAME")
    p = power()
    require(
        power_ok(p)
        and list(npu.values()) == ["Intel(R) AI Boost", "3720", "1005540", "524291"]
        and "255H" in cpu
        and sys.getwindowsversion().build == 26300
        and platform.python_version() == "3.11.0"
        and np.__version__ == "2.4.6",
        "Host eligibility failure " + str((npu, p)),
    )
    plugin = {
        d: {name: [v.build_number, v.description] for name, v in core.get_versions(d).items()}
        for d in ["CPU", "NPU"]
    }
    env = dict(
        utc=now(),
        pid=os.getpid(),
        git=git("rev-parse", "HEAD"),
        python=sys.version,
        windows=platform.version(),
        cpu=cpu,
        npu=npu,
        power=p,
        devices=devices,
        version=version,
        build=ov.__version__,
        location=relative(ov.__file__),
        plugins=plugin,
        properties=list(map(str, core.get_property("NPU", "SUPPORTED_PROPERTIES"))),
        packages={d.name: d.version for d in metadata.distributions()},
        variables={
            k: portable(v)
            for k, v in os.environ.items()
            if k.startswith(("OV_", "OPENVINO_", "NPU_", "OMP_", "ZE_", "MKL_", "PYTHON", "XDG_CACHE_"))
            or k in ("TEMP", "TMP")
        },
    )
    env["loaded"] = modules(version)
    return core, env


def smoke(v):
    out = BASE / "environment" / v
    out.mkdir(parents=True)
    core, env = environment(v)
    info = read(Path(sys.prefix) / "install.json")
    env["wheels"] = {d["metadata"]["name"]: d["download_info"] for d in info["install"]}
    for cmd in ["freeze", "check"]:
        env[cmd] = subprocess.check_output([sys.executable, "-m", "pip", cmd], text=True)
    # Fixed ordinary ranks with ties spanning tiles, distinct from every panel shape.
    a = np.resize(np.array([3, 1, 7, 2, 7, 4], np.float16), 193)
    env["smoke"] = {}
    for name in NAMES:
        data, build = prepare(a, name, 5, 128)
        model = build()
        for backend in ["CPU", "NPU"]:
            r = env["smoke"][name + "_" + backend] = {}
            try:
                exe = core.compile_model(model, backend, config(name) if backend == "NPU" else {})
                r["devices"] = placement(exe, backend)
                req = exe.create_infer_request()
                req.infer({0: data})
                values, ids = [req.get_output_tensor(j).data.copy() for j in range(2)]
                r.update(ids=ids.tolist(), values=values.tolist(), checks=check(a, name, 5, values, ids))
                if backend == "NPU":
                    if "after_compile" not in env:
                        env["after_compile"] = modules(v)
                    for key in ["NPU_COMPILER_VERSION", "NPU_COMPILER_TYPE", "LOADED_FROM_CACHE"]:
                        try:
                            r[key] = str(exe.get_property(key))
                        except Exception as e:
                            r[key] = portable(repr(e))
            except Exception as e:
                r["error"] = portable(repr(e))
    env["end"] = now()
    save(out / "preflight.json", env)
    for key, r in env["smoke"].items():
        print(key, r.get("error", r.get("checks", {}).get("complete")))
    print(list(env.get("after_compile", {})))


if __name__ == "__main__":
    smoke(sys.argv[1])
