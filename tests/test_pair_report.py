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


def test_protocol_gate_treats_zero_net_matches_as_a_tie(monkeypatch, tmp_path):
    import copy
    import importlib
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("pair_report")
    methods = ("lora", "dora", "kan_lora")
    control, candidate = [], []
    reports = [{"groups": []}, {"groups": []}]
    for dataset in ("spider", "pauq"):
        for seed in range(3):
            before, after = [{"dataset": dataset, "seed": seed, "metrics": {},
                              "questions": [{"answers": {"none": {"sql": "SELECT 1"}}}] * 1034}
                             for _ in range(2)]
            for method in methods:
                if method == "lora" and dataset == "spider":
                    old_hits, new_hits = (500, 503, 503)[seed], (501, 505, 500)[seed]
                else:
                    old_hits, new_hits = 500, 500 + int(dataset == "pauq")
                before["metrics"][method] = {"matches": old_hits}
                after["metrics"][method] = {"matches": new_hits}
                card = {
                    "dataset": dataset, "method": method, "seed": seed,
                    "config": {"data_root": "data", "train": {"epochs": 2}},
                    "provenance": {"indices": {"validation": [0], "train": [1]},
                                   "file_hashes": {}},
                    "versions": {}, "git_commit": "test",
                    "metrics": {"execution_accuracy": old_hits / 1034, "exact_match": 0.5},
                }
                control.append(card)
                fresh = copy.deepcopy(card)
                fresh["config"].update(train={"epochs": 3}, epoch_selection="validation_ea")
                fresh["provenance"]["file_hashes"][f"data/{dataset}/db.sqlite"] = "validated"
                fresh["metrics"].update(
                    execution_accuracy=new_hits / 1034,
                    epoch_selection={"selected_epoch": 1, "candidates": [
                        {"epoch": epoch, "execution_accuracy": 0.5} for epoch in (1, 2, 3)
                    ]},
                )
                candidate.append(fresh)
            reports[0]["groups"].append(before)
            reports[1]["groups"].append(after)

    monkeypatch.setattr(module, "load_cards", {"control": control, "candidate": candidate}.__getitem__)
    monkeypatch.setattr(module, "validate_comparability", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "load_examples", lambda *_: [SimpleNamespace(db_id="db")])
    monkeypatch.setattr(module, "database_path", lambda root, *args: root / "db.sqlite")
    monkeypatch.setattr(module, "checked_path", lambda *args: None)

    comparison = module.compare_protocols("control", "candidate", *reports, tmp_path)
    assert comparison["accepted"] == "two_epochs"
    assert comparison["datasets"]["spider"]["mean_ea_delta_pp"] == 0

    candidate[0]["metrics"]["epoch_selection"]["selected_epoch"] = 2
    with pytest.raises(ValueError, match="выбранная эпоха"):
        module.compare_protocols("control", "candidate", *reports, tmp_path)
