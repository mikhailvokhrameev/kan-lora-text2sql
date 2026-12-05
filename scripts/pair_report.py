"""Парное сравнение сохранённых ответов и автономный просмотрщик."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from random import Random
from statistics import mean

from make_tables import METHODS, _conditions, load_cards, validate_comparability

from kanlora.data.loaders import LAYOUTS, database_path, load_examples
from kanlora.eval.exact_match import exact_match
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


def build_group(predictions_by_run, root, dataset, seed, cards, historical):
    layout = LAYOUTS[dataset]
    dataset_root = root / dataset
    checked_path(dataset_root / layout.eval_file, cards["none"], root)
    tables = dataset_root / layout.tables_file
    checked_path(tables, cards["none"], root)
    examples = load_examples(dataset_root, layout, "eval")
    predictions = {method: predictions_by_run[card["run_id"]] for method, card in cards.items()}
    for method, rows in predictions.items():
        if [row["index"] for row in rows] != list(range(len(examples))):
            raise ValueError(f"{dataset}/{method}/{seed}: требуется полный dev в исходном порядке")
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
        recomputed_em = exact_match(
            [row["gold_sql"] for row in predictions[method]],
            [row["predicted_sql"] for row in predictions[method]],
            [row["db_id"] for row in predictions[method]], tables,
        )
        if recomputed_em != metrics[method]["exact_match"]:
            raise ValueError(f"{dataset}/{method}/{seed}: пересчитанная EM отличается от карточки")
    return {"dataset": dataset, "seed": seed, "counts": counts, "questions": questions,
            "metrics": metrics, "delta_pp": 100 * (counts["kan_only"] - counts["lora_only"]) / len(questions),
            "bootstrap_95_pp": paired_interval(questions)}


def build_report(directory, root, seeds, historical):
    predictions_by_run = {}
    cards = load_cards(directory, predictions_by_run=predictions_by_run)
    validate_comparability(cards, allow_multiple_seeds=True)
    for card in cards:
        provenance = card["provenance"]
        if (card["config"]["run_kind"] != "final" or not provenance["device"].startswith("cuda")
                or "GTX 1080 Ti" not in provenance["gpu_name"]
                or provenance["compute_capability"] != [6, 1]
                or provenance.get("tracked_tree_dirty") is not False):
            raise ValueError("сводка требует полные итоговые прогоны GTX 1080 Ti на чистой ревизии")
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
            groups.append(build_group(predictions_by_run, root, dataset, seed, group, historical))
    return {"historical": historical, "revision": revisions.pop(), "groups": groups}


def compare_protocols(control_dir, candidate_dir, control_report, candidate_report, root):
    def training_cells(directory):
        cards = load_cards(directory)
        validate_comparability(cards, allow_multiple_seeds=True)
        return {(c["dataset"], c["method"], c["seed"]): c for c in cards if c["method"] != "none"}

    control, candidate = map(training_cells, (control_dir, candidate_dir))
    def group_index(report):
        return {(group["dataset"], group["seed"]): group for group in report["groups"]}

    control_groups = group_index(control_report)
    candidate_groups = group_index(candidate_report)
    for key, group in control_groups.items():
        before = [q["answers"]["none"]["sql"] for q in group["questions"]]
        after = [q["answers"]["none"]["sql"] for q in candidate_groups[key]["questions"]]
        if before != after:
            raise ValueError(f"{key}: требуется копия одной и той же базовой оценки")

    validation_paths = {}
    for dataset in LAYOUTS:
        layout = LAYOUTS[dataset]
        dataset_root = root / dataset
        train = load_examples(dataset_root, layout, "train")
        card = candidate[dataset, ADAPTERS[0], 0]
        checked_path(dataset_root / layout.train_file, card, root)
        indices = card["provenance"]["indices"]
        selected = indices["validation"]
        if not selected or len(selected) != len(set(selected)) or set(selected) & set(indices["train"]):
            raise ValueError(f"{dataset}: некорректная валидационная подвыборка")
        paths = {database_path(dataset_root, layout, train[index].db_id) for index in selected}
        for path in paths:
            checked_path(path, card, root)
        validation_paths[dataset] = paths

    rows = []
    for key in sorted(control):
        dataset, method, seed = key
        before = control_groups[dataset, seed]
        after = candidate_groups[dataset, seed]
        ea_delta_pp = Fraction(100 * (after["metrics"][method]["matches"] - before["metrics"][method]["matches"]),
                               len(before["questions"]))
        baseline, selected = control[key], candidate[key]
        left = _conditions(baseline, baseline_pair=False, kan_pair=True)
        right = _conditions(selected, baseline_pair=False, kan_pair=True)
        if (left.pop("config.train.epochs") != 2 or right.pop("config.train.epochs") != 3
                or right.pop("config.epoch_selection", None) != "validation_ea"):
            raise ValueError(f"{key}: требуется контроль двух эпох и выбор из трёх по EA")
        for path in validation_paths[dataset]:
            saved_path = Path(selected["config"]["data_root"]) / path.relative_to(root)
            field = f"provenance.file_hashes.{saved_path}"
            if field not in right:
                raise ValueError(f"{key}: нет хэша валидационной базы {saved_path}")
            if field not in left:
                right.pop(field)
        if left != right:
            raise ValueError(f"{key}: условия контроля и выбора эпохи различаются")
        selection = selected["metrics"]["epoch_selection"]
        scores = selection["candidates"]
        if ([score["epoch"] for score in scores] != [1, 2, 3]
                or any(not 0 <= score["execution_accuracy"] <= 1 for score in scores)):
            raise ValueError(f"{key}: некорректные валидационные оценки")
        selected_epoch = selection["selected_epoch"]
        if selected_epoch != max(scores, key=lambda score: score["execution_accuracy"])["epoch"]:
            raise ValueError(f"{key}: выбранная эпоха не следует правилу валидационной EA")
        rows.append({
            "dataset": key[0], "method": key[1], "seed": key[2], "selected_epoch": selected_epoch,
            "ea_delta_pp": ea_delta_pp,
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
    for item in datasets.values():
        for key in item:
            item[key] = float(item[key])
    for row in rows:
        row["ea_delta_pp"] = float(row["ea_delta_pp"])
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
    if args.candidate and (args.historical or seeds != [0, 1, 2]):
        parser.error("сравнение протоколов требует новую матрицу с зёрнами 0, 1, 2")
    report = build_report(args.results, args.data_root, seeds, args.historical)
    if args.candidate:
        candidate = build_report(args.candidate, args.data_root, seeds, historical=False)
        comparison = compare_protocols(args.results, args.candidate, report, candidate, args.data_root)
        if comparison["accepted"] == "validation_ea":
            report = candidate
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
