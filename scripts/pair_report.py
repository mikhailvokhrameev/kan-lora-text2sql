"""Парное сравнение сохранённых ответов и автономный просмотрщик."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from make_tables import METHODS, _conditions, load_cards, validate_comparability

from kanlora.data.loaders import LAYOUTS, database_path, load_examples
from kanlora.eval.execution import _outer_order_by, execute_query, results_match

HISTORICAL_REVISION = "068b22a3cfa92c4b29986c9bb7b990a436a993b1"
ADAPTERS = METHODS[1:]
OUTCOMES = ("both", "kan_only", "lora_only", "neither")


def checked_path(path, card, root):
    saved_root = Path(card["config"]["data_root"])
    key = str(saved_root / path.relative_to(root))
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != card["provenance"]["file_hashes"].get(key):
        raise ValueError(f"{path}: SHA-256 отличается от карточки")


def paired_interval(questions):
    by_database = defaultdict(list)
    for question in questions:
        answers = question["answers"]
        by_database[question["db_id"]].append(
            int(answers["kan_lora"]["match"]) - int(answers["lora"]["match"])
        )
    clusters = [(sum(values), len(values)) for values in by_database.values()]
    random = Random(0)
    estimates = []
    for _ in range(2000):
        sample = random.choices(clusters, k=len(clusters))
        estimates.append(100 * sum(value for value, _ in sample) / sum(n for _, n in sample))
    estimates.sort()
    return [estimates[50], estimates[1949]]


def compare(gold, answer, sql, historical):
    if historical and "order by" not in sql.lower():
        return not answer.failed and sorted(map(repr, gold.rows)) == sorted(map(repr, answer.rows))
    ordered = "order by" in sql.lower() if historical else _outer_order_by(sql)
    return results_match(gold, answer, ordered)


def display(sql, result):
    return {"sql": sql, "failed": result.failed,
            "rows": [repr(row)[:500] for row in (result.rows or [])[:10]],
            "row_count": len(result.rows or [])}


def build_group(directory, root, dataset, seed, cards, historical):
    layout = LAYOUTS[dataset]
    dataset_root = root / dataset
    checked_path(dataset_root / layout.eval_file, cards["none"], root)
    examples = load_examples(dataset_root, layout, "eval")
    predictions = {}
    for method, card in cards.items():
        run_id = card["run_id"]
        if Path(run_id).name != run_id or run_id in ("", ".", ".."):
            raise ValueError(f"недопустимый run_id: {run_id}")
        path = directory / run_id / card["artifacts"]["predictions"]
        predictions[method] = [json.loads(line) for line in path.read_text().splitlines()]
        if [row["index"] for row in predictions[method]] != list(range(len(examples))):
            raise ValueError(f"{path}: требуется полный dev в исходном порядке")
    databases = {
        db_id: database_path(dataset_root, layout, db_id)
        for db_id in sorted({example.db_id for example in examples})
    }
    for path in databases.values():
        checked_path(path, cards["none"], root)

    counts = dict.fromkeys(OUTCOMES, 0)
    wins = Counter()
    questions = []
    for index, example in enumerate(examples):
        first = predictions["none"][index]
        gold_sql = first["gold_sql"]
        if first["db_id"] != example.db_id or gold_sql != example.query:
            raise ValueError(f"{dataset}:{index}: эталон отличается от dev")
        database = databases[example.db_id]
        gold = execute_query(database, gold_sql)
        if gold.failed:
            raise ValueError(f"{dataset}:{index}: ошибка исполнения эталона")
        answers = {}
        for method, rows in predictions.items():
            row = rows[index]
            if (row["db_id"], row["gold_sql"]) != (example.db_id, gold_sql):
                raise ValueError(f"{dataset}:{index}: расходятся база или эталон у {method}")
            sql = row["predicted_sql"]
            answer = execute_query(database, sql)
            if answer.data_error:
                raise ValueError(f"{dataset}:{index}: ошибка чтения базы")
            match = compare(gold, answer, gold_sql, historical)
            wins[method] += match
            answers[method] = {**display(sql, answer), "match": match}
        pair = (answers["kan_lora"]["match"], answers["lora"]["match"])
        outcome = {(True, True): "both", (True, False): "kan_only",
                   (False, True): "lora_only", (False, False): "neither"}[pair]
        counts[outcome] += 1
        questions.append({"index": index, "db_id": example.db_id, "question": example.question,
                          "gold": display(gold_sql, gold), "answers": answers, "outcome": outcome})

    metrics = {}
    for method, card in cards.items():
        metrics[method] = {**card["metrics"], "matches": wins[method],
                           "trainable_parameters": card["trainable_parameters"],
                           "peak_memory_bytes": card["peak_memory_bytes"]}
        if wins[method] / len(questions) != metrics[method]["execution_accuracy"]:
            raise ValueError(f"{dataset}/{method}/{seed}: пересчитанная EA отличается от карточки")
    return {"dataset": dataset, "seed": seed, "counts": counts, "questions": questions,
            "metrics": metrics, "delta_pp": 100 * (counts["kan_only"] - counts["lora_only"]) / len(questions),
            "bootstrap_95_pp": paired_interval(questions)}


def build_report(directory, root, seeds, historical):
    cards = load_cards(directory)
    validate_comparability(cards, allow_multiple_seeds=True)
    by_cell = {(card["dataset"], card["method"], card["seed"]): card for card in cards}
    baseline_seed = {}
    for dataset in LAYOUTS:
        baseline = [seed for ds, method, seed in by_cell if ds == dataset and method == "none"]
        if len(baseline) != 1 or baseline[0] != seeds[0]:
            raise ValueError(f"{dataset}: нужна одна базовая оценка на первом зерне")
        baseline_seed[dataset] = baseline[0]
    expected = {(dataset, method, seed) for dataset in LAYOUTS for method in ADAPTERS for seed in seeds}
    expected.update((dataset, "none", seed) for dataset, seed in baseline_seed.items())
    if by_cell.keys() != expected:
        raise ValueError(f"неполная или лишняя матрица: {sorted(by_cell.keys() ^ expected)}")
    revisions = {card["git_commit"] for card in cards}
    if len(revisions) != 1 or historical != (revisions == {HISTORICAL_REVISION}):
        raise ValueError("требуется единая ревизия и явный --historical для принятой старой матрицы")
    groups = []
    for dataset in LAYOUTS:
        for seed in seeds:
            group = {method: by_cell[dataset, method, seed] for method in ADAPTERS}
            group["none"] = by_cell[dataset, "none", baseline_seed[dataset]]
            groups.append(build_group(directory, root, dataset, seed, group, historical))
    return {"historical": historical, "revision": revisions.pop(), "groups": groups}


def compare_protocols(control_dir, candidate_dir, seeds):
    def training_cells(directory):
        cards = load_cards(directory)
        validate_comparability(cards, allow_multiple_seeds=True)
        return {(c["dataset"], c["method"], c["seed"]): c for c in cards if c["method"] != "none"}

    control, candidate = map(training_cells, (control_dir, candidate_dir))
    expected = {(dataset, method, seed) for dataset in LAYOUTS for method in ADAPTERS for seed in seeds}
    if control.keys() != expected or candidate.keys() != expected:
        raise ValueError("для сравнения протоколов нужны все адаптеры на общих зёрнах")

    rows = []
    for key in sorted(expected):
        baseline, selected = control[key], candidate[key]
        left = _conditions(baseline, baseline_pair=False, kan_pair=True)
        right = _conditions(selected, baseline_pair=False, kan_pair=True)
        if (left.pop("config.train.epochs") != 2 or right.pop("config.train.epochs") != 3
                or right.pop("config.epoch_selection", None) != "validation_ea"):
            raise ValueError(f"{key}: требуется контроль двух эпох и выбор из трёх по EA")
        for field in right.keys() - left.keys():
            if field.startswith("provenance.file_hashes."):
                right.pop(field)
        if left != right:
            raise ValueError(f"{key}: условия контроля и выбора эпохи различаются")
        selected_epoch = selected["metrics"]["epoch_selection"]["selected_epoch"]
        rows.append({
            "dataset": key[0], "method": key[1], "seed": key[2], "selected_epoch": selected_epoch,
            "ea_delta_pp": 100 * (selected["metrics"]["execution_accuracy"] - baseline["metrics"]["execution_accuracy"]),
            "em_delta_pp": 100 * (selected["metrics"]["exact_match"] - baseline["metrics"]["exact_match"]),
        })

    datasets = {}
    for dataset in LAYOUTS:
        subset = [row for row in rows if row["dataset"] == dataset]
        datasets[dataset] = {"mean_ea_delta_pp": mean(row["ea_delta_pp"] for row in subset),
                             "kan_lora_ea_delta_pp": mean(row["ea_delta_pp"] for row in subset
                                                         if row["method"] == "kan_lora")}
    accept = all(item["mean_ea_delta_pp"] > 0 and item["kan_lora_ea_delta_pp"] >= 0
                 for item in datasets.values())
    return {"accepted": "validation_ea" if accept else "two_epochs", "datasets": datasets, "cells": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--candidate", type=Path, help="каталог выбора эпохи для сравнения с --results")
    args = parser.parse_args()
    seeds = sorted(set(args.seeds or ([0] if args.historical else [0, 1, 2])))
    if args.historical and seeds != [0]:
        parser.error("историческая матрица содержит только seed=0")
    results = args.results
    comparison = None
    if args.candidate:
        if args.historical or seeds != [0, 1, 2]:
            parser.error("сравнение протоколов требует новую матрицу с зёрнами 0, 1, 2")
        comparison = compare_protocols(results, args.candidate, seeds)
        if comparison["accepted"] == "validation_ea":
            results = args.candidate
    report = build_report(results, args.data_root, seeds, args.historical)
    if comparison:
        report["protocol_comparison"] = comparison
    args.output.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, ensure_ascii=False)
    (args.output / "pairs.json").write_text(serialized, encoding="utf-8")
    template = Path(__file__).with_name("pair_viewer.html").read_text(encoding="utf-8")
    (args.output / "viewer.html").write_text(
        template.replace("__PAIR_REPORT__", serialized.replace("<", r"\u003c")), encoding="utf-8"
    )
    for group in report["groups"]:
        print(group["dataset"], group["seed"], group["counts"],
              f'{group["delta_pp"]:+.2f} п. п.')


if __name__ == "__main__":
    main()
