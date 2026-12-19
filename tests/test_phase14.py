from types import SimpleNamespace
import numpy as np
import pytest
from scripts.phase14_common import (
    BASE,
    OLD,
    ROOT,
    check,
    placement,
    read,
    reference,
    save,
    sha,
    source,
    verify,
    VERSIONS,
)
from scripts.phase14_metrics import status, transitions, cross, fingerprint, regions, adjacent_masks
from scripts.phase14_environment import isolation


def evaluate(a, i, v=None, name="fp16"):
    i = np.array(i)
    a = np.array(a, np.float16)
    if v is None:
        v = source(a, name)[i]
    return check(a, name, len(i), np.array([v]), i[None, None, :])


def test_ties():
    assert evaluate([0.0, -0.0, -1], [0, 1])["complete"]
    for name in ["int32", "fp16"]:
        r = evaluate([0.0, -0.0], [1], name=name)
        assert r["membership"] and not r["stable"] and not r["complete"]
    assert evaluate([3, 3, 2], [0, 1])["complete"]


def test_subnormals_and_order():
    u = 2**-24
    a = [-u, -2 * u, 0, u]
    assert evaluate(a, [3, 2, 0])["complete"]
    assert evaluate(a, [3, 2, 0], name="int32")["complete"]
    assert not evaluate(a, [3, 2, 0], [u, 0, 0])["values"]
    r = evaluate([4, 3, 3], [1, 2])
    assert r["returned_sorted"] and not r["membership"]
    r = evaluate(a, [0, 3], [1, 0])
    assert not r["source_sorted"] and r["returned_sorted"]
    assert not evaluate(a, [3, 2], [0, u])["returned_sorted"]
    assert fingerprint(np.array([-0.0])) != fingerprint(np.array([0.0]))


@pytest.mark.parametrize("ids", [[0, 0], [-1, 0], [2, 0], [0.0, 1.0]])
def test_malformed(ids):
    assert not evaluate([2, 1], ids, [2, 1])["structure"]
    assert not check(np.ones(2, np.float16), "fp16", 1, np.ones((1, 1)), np.array([[0]]))["structure"]


def test_witness():
    a = np.full(257, -1, np.float16)
    a[:10] = np.arange(1, 11) * 2**-24
    a[128:138] = np.arange(20, 10, -1) * 2**-24
    a[-1] = -(2**-24)
    c = next(
        c
        for c in read(OLD / "inputs/manifest.json")["numerical"]
        if c["id"] == "cross_tile_boundary_W128_K10"
    )
    assert a.tobytes() == np.load(ROOT / c["path"]).tobytes()
    assert list(reference(a, 10)) == list(range(128, 138))
    m = cross(a, 10, np.arange(10))
    assert m["loss"] == 1 and m["wrong_ranks"] == list(range(20, 10, -1))


def test_pairing():
    a = dict(enumerate("PPFF"))
    b = dict(enumerate("PFPF"))
    d = transitions(a, b)
    assert [d[s] for s in ["PP", "PF", "FP", "FF"]] == [[0], [1], [2], [3]]
    assert d["jaccard"] == 1 / 3
    assert transitions({1: "P"}, {1: "P"})["jaccard"] is None
    x = [dict(session=s, repeat=j, m=True) for s in (1, 2, 3) for j in (0, 1)]
    assert status(x, "m") == "P"
    assert status(x[:-1], "m") == "missing"
    assert status([], "m", True) == "unsupported"
    x[1]["m"] = False
    assert status(x, "m") == "inconsistent"
    assert transitions(a, {0: "unsupported"})["unpaired"][0] == ["P", "unsupported"]


def test_integrity(tmp_path):
    p = tmp_path / "record"
    save(p, {"a": 1})
    with pytest.raises(FileExistsError):
        save(p, {})
    d = {p: sha(p)}
    verify(d)
    p.write_text("changed")
    with pytest.raises(RuntimeError):
        verify(d)
    with pytest.raises(RuntimeError):
        placement(SimpleNamespace(get_property=lambda _: ["CPU"]), "NPU")
    with pytest.raises(RuntimeError):
        isolation(
            VERSIONS[0],
            ROOT / ".venv-phase14-2026.4.1" / "openvino",
            [ROOT / ".venv-phase14-2026.3.1" / "openvino.dll"],
        )


def test_adjacent():
    a = np.array([[-(2**-24), 0], [0.0, -0.0], [0, 2**-24]], np.float16)
    assert regions(a)["signed_zero"].tolist() == [False, True, False]
    assert not adjacent_masks(a, a[:, 1:], np.array([[1], [0], [1]]))["complete"].any()


def test_determinism(tmp_path):
    if not (BASE / "analysis/P14-7.json").exists():
        pytest.skip("requires archived panel")
    from scripts.phase14_analyze import analyze

    out = tmp_path / "out"
    analyze(out)
    for path in out.glob("*.json"):
        assert sha(path) == sha(BASE / "analysis" / path.name)
