"""Isolate CUDA dependencies from the project's OpenVINO installation.
Copy only RECORD-verified files of the existing locked torch dependency set.
"""

import base64
import importlib.metadata as md
from pathlib import Path
import shutil
import sys
from scripts.phase14_common import ROOT, OLD, BASE, require, save, sha

target = ROOT / ".cache-phase14/controls"
names = [
    "torch",
    "filelock",
    "typing_extensions",
    "sympy",
    "networkx",
    "Jinja2",
    "fsspec",
    "mpmath",
    "MarkupSafe",
]


def mirror():
    target.mkdir(parents=True)
    src = ROOT / ".venv/Lib/site-packages"
    requirements = (
        (OLD / "provenance/requirements_phase13.txt").read_text().lower().replace("_", "-").splitlines()
    )
    result = {}
    for name in names:
        dist = next(
            d
            for d in md.distributions(path=[str(src)])
            if d.name.lower().replace("_", "-") == name.lower().replace("_", "-")
        )
        require(f"{name}=={dist.version}".lower().replace("_", "-") in requirements, name)
        n = 0
        for f in dist.files:
            if not f.hash or ".." in f.parts or f.suffix == ".pyc":
                continue
            dst = target / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / f, dst)
            require(
                f.hash.mode == "sha256"
                and base64.urlsafe_b64encode(bytes.fromhex(sha(dst))).decode().rstrip("=")
                == f.hash.value,
                str(f),
            )
            n += 1
        result[name] = dict(version=dist.version, files=n, record=sha(dist._path / "RECORD"))
    save(BASE / "performance/controls.json", result)


def preflight(v):
    import subprocess
    import torch
    import numpy as np
    from scripts.phase13_common import reference, runners
    from scripts.phase14_environment import environment, modules, portable

    core, env = environment(v)
    require(Path(torch.__file__).is_relative_to(target), "torch isolation")
    a = np.load(ROOT / "results/phase5/sift1m/q0000_n1000000_neg_l2_f16.npy")
    expected = reference(a, 10)
    rr, placement, _, errors = runners(len(a), 10, 256)
    if "cpp" in placement:
        placement["cpp"]["library"] = Path(placement["cpp"]["library"]).relative_to(ROOT).as_posix()
    r = dict(
        environment=env,
        cuda=torch.cuda.get_device_name(),
        torch=torch.__version__,
        placement=placement,
        errors=errors,
        outputs={},
        expected=expected.tolist(),
    )
    for n, runner in rr.items():
        try:
            y = runner.run(a)
            ids = y if isinstance(y, np.ndarray) else y.indices
            r["outputs"][n] = ids.tolist()
        except Exception as e:
            errors[n] = portable(repr(e))
    r["loaded"] = modules(v)
    r["pip_check"] = subprocess.run(
        [sys.executable, "-m", "pip", "check"], text=True, capture_output=True
    ).stdout
    r["pip_freeze"] = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    save(BASE / "performance" / v / "control_smoke.json", r)
    print(v, errors, {n: x == expected.tolist() for n, x in r["outputs"].items()}, r["pip_check"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        mirror()
    else:
        preflight(sys.argv[1])
