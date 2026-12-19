"""Seal once and check every Phase 14 file, including all frozen dependencies."""

import sys
from scripts.phase14_common import ROOT, BASE, hashes, read, save, verify, require, sha
from scripts.phase14_freeze import frozen


def inventory():
    files = [p for p in BASE.rglob("*") if p != BASE / "artifact_manifest.json"]
    for folder, pattern in [
        ("scripts", "*phase14*"),
        ("tests", "test_phase14*.py"),
        ("docs", "PHASE14_*.md"),
    ]:
        files.extend((ROOT / folder).glob(pattern))
    files.extend([ROOT / ".gitignore", ROOT / ".gitattributes"])
    p = frozen()
    files.extend(ROOT / item["path"] for item in p["inputs"])
    files.extend(ROOT / path for path in p["adjacent_inputs"])
    files.extend(ROOT / path for path in read(BASE / "freeze.json")["files"])
    return hashes(files)


if __name__ == "__main__":
    manifest = BASE / "artifact_manifest.json"
    entries = inventory()
    if "--seal" in sys.argv:
        save(manifest, dict(algorithm="SHA-256", file_sha256=entries))
    recorded = read(manifest)["file_sha256"]
    verify(recorded)
    require(entries == recorded, "inventory changed")
    print(len(entries), "files verified", sha(manifest))
