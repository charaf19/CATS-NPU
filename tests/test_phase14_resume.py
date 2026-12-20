"""Tests for the checkpoint boundary and paired latency statistics. No device use."""

import numpy as np
import pytest
from scripts import phase14_resume as resume
from scripts.phase14_common import read, save
from scripts.phase14_complete import contrasts
from scripts.phase14_crosscheck import check_stats


def test_remaining_schedule(tmp_path, monkeypatch):
    plan = read(resume.P / "protocol.json")
    monkeypatch.setattr(resume, "P", tmp_path)
    monkeypatch.setattr(resume, "LOGS", tmp_path / "logs")
    remaining = resume.pending(plan)
    assert len(remaining) == 21 and remaining == plan["schedule"][15:]
    assert all(j >= 6 for j, v in remaining)
    j, v = remaining[-1]
    (tmp_path / v / f"session{j:02d}").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="existing evidence"):
        resume.pending(plan)


def test_missing_exit_exception_is_specific(tmp_path, monkeypatch):
    assert resume.launch_status(*resume.GAP) is None
    monkeypatch.setattr(resume, "LOGS", tmp_path)
    (tmp_path / "06-2026.3.1.txt").touch()
    with pytest.raises(FileNotFoundError):
        resume.launch_status(6, "2026.3.1")
    save(tmp_path / "06-2026.3.1.json", {"code": 1})
    with pytest.raises(RuntimeError, match="nonzero"):
        resume.launch_status(6, "2026.3.1")
    (tmp_path / "05-2026.3.1.txt").touch()
    save(tmp_path / "05-2026.3.1.json", {"code": 0})
    with pytest.raises(RuntimeError, match="changed checkpoint"):
        resume.launch_status(*resume.GAP)


def test_counterbalance():
    plan = read(resume.P / "protocol.json")
    for j in range(1, 13):
        queries = list(resume.expected_order(plan, j))
        assert len(queries) == 8
        for _, order in queries:
            for m in plan["methods"]:
                assert sorted(pos for b, pos, method in order if method == m and b >= 0) == list(
                    range(6)
                )


def test_interruption_sensitivity():
    plan = {"bootstrap": 50000, "seed": 141414}
    x = np.log(np.array([1.25] * 4 + [3] + [1.25] * 7))
    full, sensitivity = contrasts(plan, {("A", "int32/fp32"): x, ("B", "int32/fp32"): None})
    check_stats(x.tolist(), full[0], plan)
    assert not full[1]["eligible"] and full[1]["ratio"] is None
    assert [r["sessions"] for r in sensitivity[:4]] == [12, 11, 5, 7]
    assert [r["ratio"] for r in sensitivity[1:4]] == pytest.approx([1.25, (1.25**4 * 3) ** 0.2, 1.25])
