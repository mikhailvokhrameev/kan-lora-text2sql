import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_historical_pair_report(tmp_path):
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/spider").is_dir() or not (root / "data/pauq").is_dir():
        pytest.skip("требуются локальные Spider и PAUQ")
    result = subprocess.run(
        [sys.executable, "scripts/pair_report.py", "--results", "results/v2/final",
         "--output", str(tmp_path), "--historical"],
        cwd=root, check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "pairs.json").read_text())
    assert report["historical"]
    assert {item["dataset"] for item in report["groups"]} == {"spider", "pauq"}
    expected = {"spider": (489, 42, 50, 453), "pauq": (345, 71, 46, 614)}
    for group in report["groups"]:
        assert tuple(group["counts"].values()) == expected[group["dataset"]]
        assert sum(group["counts"].values()) == len(group["questions"])
        assert group["seed"] == 0
    assert (tmp_path / "viewer.html").is_file()
