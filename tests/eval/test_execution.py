"""Проверки Execution Accuracy.

Сравниваются результаты исполнения, а не тексты запросов: запрос, написанный
иначе, но дающий тот же ответ, засчитывается. Именно этим метрика отличается
от Exact Match, и именно поэтому она нужна отдельно.
"""

import sqlite3
import time
from pathlib import Path

import pytest

from kanlora.data.spider import SPIDER_LAYOUT
from kanlora.eval.execution import (
    count_available_databases,
    execute_query,
    execution_accuracy,
    results_match,
)

DB = "shop"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "database" / DB
    path.mkdir(parents=True)
    connection = sqlite3.connect(path / f"{DB}.sqlite")
    connection.executescript(
        """
        CREATE TABLE item (id INTEGER, name TEXT, price INTEGER);
        INSERT INTO item VALUES (1, 'apple', 30), (2, 'pear', 10), (3, 'plum', 20);
        """
    )
    connection.commit()
    connection.close()
    return tmp_path


def test_executes_and_returns_rows(root: Path) -> None:
    outcome = execute_query(root / "database" / DB / f"{DB}.sqlite", "SELECT count(*) FROM item")
    assert outcome.failed is False
    assert outcome.rows == [(3,)]


def test_endless_query_is_interrupted_by_timeout(root: Path) -> None:
    # Бесконечный рекурсивный CTE: без настоящего дедлайна исполнения
    # fetchall() не вернулся бы никогда (connect(timeout=...) этого не покрывает).
    endless = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT count(*) FROM c"
    )
    database = root / "database" / DB / f"{DB}.sqlite"

    started = time.monotonic()
    outcome = execute_query(database, endless, timeout=0.3)
    elapsed = time.monotonic() - started

    assert outcome.failed is True
    assert outcome.rows is None
    assert elapsed < 5.0
    # после прерывания база остаётся пригодной: соединение закрыто, файл не заблокирован
    assert execute_query(database, "SELECT count(*) FROM item").rows == [(3,)]


def test_broken_query_is_reported_not_raised(root: Path) -> None:
    outcome = execute_query(root / "database" / DB / f"{DB}.sqlite", "SELECT FROM nowhere")
    assert outcome.failed is True
    assert outcome.rows is None


def test_missing_database_is_reported_not_raised(tmp_path: Path) -> None:
    outcome = execute_query(tmp_path / "absent.sqlite", "SELECT 1")
    assert outcome.failed is True


def test_row_order_is_ignored_without_order_by(root: Path) -> None:
    """Без ORDER BY порядок строк в SQL не определён, и требовать его нельзя."""
    database = root / "database" / DB / f"{DB}.sqlite"
    ascending = execute_query(database, "SELECT name FROM item ORDER BY price")
    descending = execute_query(database, "SELECT name FROM item ORDER BY price DESC")

    assert results_match(ascending, descending, order_matters=False) is True
    assert results_match(ascending, descending, order_matters=True) is False


def test_failed_execution_never_matches(root: Path) -> None:
    database = root / "database" / DB / f"{DB}.sqlite"
    good = execute_query(database, "SELECT 1")
    bad = execute_query(database, "SELECT FROM")
    assert results_match(good, bad, order_matters=False) is False
    assert results_match(bad, bad, order_matters=False) is False


def test_accuracy_counts_equivalent_rewrites_as_correct(root: Path) -> None:
    """Главное свойство метрики: другой текст, тот же ответ — засчитано."""
    score = execution_accuracy(
        gold=["SELECT name FROM item WHERE price > 15"],
        predicted=["SELECT name FROM item WHERE NOT price <= 15"],
        db_ids=[DB],
        root=root,
        layout=SPIDER_LAYOUT,
    )
    assert score == pytest.approx(1.0)


def test_accuracy_respects_order_by(root: Path) -> None:
    score = execution_accuracy(
        gold=["SELECT name FROM item ORDER BY price"],
        predicted=["SELECT name FROM item ORDER BY price DESC"],
        db_ids=[DB],
        root=root,
        layout=SPIDER_LAYOUT,
    )
    assert score == pytest.approx(0.0)


def test_mismatched_lengths_are_rejected(root: Path) -> None:
    with pytest.raises(ValueError, match="длины"):
        execution_accuracy(["SELECT 1"], [], [DB], root, SPIDER_LAYOUT)


def test_count_available_databases_is_zero_for_empty_input(root: Path) -> None:
    assert count_available_databases(root, SPIDER_LAYOUT, []) == 0


def test_count_available_databases_counts_present_files_only(root: Path) -> None:
    assert (
        count_available_databases(root, SPIDER_LAYOUT, [DB, "missing_db", "also_missing"]) == 1
    )


def test_count_available_databases_is_zero_when_none_found(tmp_path: Path) -> None:
    assert count_available_databases(tmp_path, SPIDER_LAYOUT, ["missing_db"]) == 0


def test_gold_error_is_data_error(root: Path) -> None:
    from kanlora.eval.execution import EvaluationDataError

    with pytest.raises(EvaluationDataError, match='shop'):
        execution_accuracy(['SELECT * FROM absent'], ['SELECT 1'], [DB], root, SPIDER_LAYOUT)


def test_invalid_prediction_is_model_miss(root: Path) -> None:
    assert execution_accuracy(['SELECT 1'], ['SELECT FROM'], [DB], root, SPIDER_LAYOUT) == 0.0


def test_complete_data_preserves_execution_accuracy(root: Path) -> None:
    assert execution_accuracy(['SELECT 1', 'SELECT 2'], ['SELECT 1', 'SELECT 3'],
                              [DB, DB], root, SPIDER_LAYOUT) == 0.5


def test_pauq_uses_own_root_and_layout(root: Path, tmp_path: Path) -> None:
    from kanlora.data.pauq import PAUQ_LAYOUT
    from kanlora.eval.execution import EvaluationDataError, validate_execution_data

    pauq_root = tmp_path / 'pauq'
    with pytest.raises(EvaluationDataError, match=DB):
        validate_execution_data(['SELECT 1'], [DB], pauq_root, PAUQ_LAYOUT)
    assert execution_accuracy(['SELECT 1'], ['SELECT 1'], [DB], root, PAUQ_LAYOUT) == 1.0


def test_database_disappearing_after_gold_is_data_error(root: Path, monkeypatch) -> None:
    from kanlora.eval import execution

    real_execute = execution.execute_query
    calls = 0

    def remove_after_gold(path, query, timeout=30.0):
        nonlocal calls
        outcome = real_execute(path, query, timeout)
        calls += 1
        if calls == 1:
            path.unlink()
        return outcome

    monkeypatch.setattr(execution, 'execute_query', remove_after_gold)
    with pytest.raises(RuntimeError, match=DB):
        execution.execution_accuracy(['SELECT * FROM item'], ['SELECT * FROM item'],
                                     [DB], root, SPIDER_LAYOUT)


def test_prediction_attach_missing_database_is_model_miss(root: Path) -> None:
    assert execution_accuracy(
        ['SELECT * FROM item'],
        ["ATTACH DATABASE '/nonexistent/unknown.sqlite' AS other"],
        [DB], root, SPIDER_LAYOUT,
    ) == 0.0


def test_transient_database_error_during_prediction_is_data_error(root: Path, monkeypatch) -> None:
    from kanlora.eval import execution

    real_execute = execution.execute_query
    calls = 0

    def transient_failure(path, query, timeout=30.0):
        nonlocal calls
        calls += 1
        if calls == 2:
            return execution.ExecutionOutcome(None, True, data_error=True)
        return real_execute(path, query, timeout)

    monkeypatch.setattr(execution, 'execute_query', transient_failure)
    with pytest.raises(execution.EvaluationDataError, match=DB):
        execution.execution_accuracy(['SELECT * FROM item'], ['SELECT * FROM item'],
                                     [DB], root, SPIDER_LAYOUT)


@pytest.mark.parametrize('ordered', [False, True])
def test_numeric_equality_and_duplicate_rows(root: Path, ordered: bool) -> None:
    database = root / 'database' / DB / f'{DB}.sqlite'
    gold = execute_query(database, 'SELECT 1 UNION ALL SELECT 1')
    equivalent = execute_query(database, 'SELECT 1.0 UNION ALL SELECT 1.0')
    missing_duplicate = execute_query(database, 'SELECT 1.0')
    assert results_match(gold, equivalent, ordered)
    assert not results_match(gold, missing_duplicate, ordered)


@pytest.mark.parametrize('gold', [
    "SELECT id, 'order by' FROM item",
    'SELECT id FROM item /* order by */',
    'SELECT id FROM item -- order by\n',
    'SELECT id FROM (SELECT id FROM item ORDER BY id)',
])
def test_accuracy_ignores_order_by_outside_outer_query(root: Path, gold: str) -> None:
    columns = "id, 'order by'" if "'order by'" in gold else 'id'
    predicted = f'SELECT {columns} FROM item ORDER BY id DESC'
    assert execution_accuracy([gold], [predicted], [DB], root, SPIDER_LAYOUT) == 1.0


def test_accuracy_detects_outer_order_by_across_comments(root: Path) -> None:
    gold = 'WITH sorted AS (SELECT id FROM item ORDER BY id DESC) SELECT id FROM sorted ORDER /*x*/ BY id'
    predicted = 'SELECT id FROM item ORDER BY id DESC'
    assert execution_accuracy([gold], [predicted], [DB], root, SPIDER_LAYOUT) == 0.0
