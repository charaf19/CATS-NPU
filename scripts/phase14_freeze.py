"""Create once after the protocol commit. Verify on every launch."""

from scripts.phase13_common import git
from scripts.phase14_common import BASE, ROOT, OLD, read, save, hashes, verify, require, now, sha


def sources():
    paths = [
        BASE / "protocol.json",
        ROOT / "docs/PHASE14_PROTOCOL.md",
        OLD / "artifact_manifest.json",
        OLD / "inputs/manifest.json",
        ROOT / "scripts/run_phase14.ps1",
        ROOT / "tests/test_phase14.py",
    ]
    paths += list((BASE / "environment").rglob("*.json"))
    paths += [ROOT / p for p in read(BASE / "protocol.json")["implementation"]]
    paths += list((ROOT / "src/cats_npu").glob("*.py"))
    return paths


def frozen():
    lock = read(BASE / "freeze.json")
    verify(lock["files"])
    p = read(BASE / "protocol.json")
    verify({x["path"]: x["sha256"] for x in p["inputs"]})
    verify(p["adjacent_inputs"])
    return p


if __name__ == "__main__":
    require(not git("status", "--porcelain"), "Commit first")
    for kind in ["numerical", "adjacent", "graph_diagnostics"]:
        require(not (BASE / kind).exists(), "Outcomes already present")
    files = hashes(sources())
    for name in files:
        require(git("rev-parse", "HEAD:" + name) == git("hash-object", "--no-filters", name), name)
    save(
        BASE / "freeze.json",
        dict(
            protocol_commit=git("rev-parse", "HEAD"),
            utc=now(),
            results_present=False,
            protocol_sha256=sha(BASE / "protocol.json"),
            files=files,
        ),
    )
    frozen()
