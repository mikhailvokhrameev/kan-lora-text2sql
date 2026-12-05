"""Исполнение SQL на sqlite и сравнение результатов.

Сравниваются результаты, а не тексты: запрос, написанный иначе, но дающий тот
же ответ, засчитывается. Порядок строк учитывается только при наличии ORDER BY
в эталонном запросе — без него порядок в SQL не определён, и требовать его
означало бы занижать метрику по случайному признаку.

Ошибка предсказания считается промахом; ошибка эталона или базы — ошибкой данных.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from kanlora.data.loaders import DatasetLayout, database_path

__all__ = [
    "EvaluationDataError",
    "ExecutionOutcome",
    "count_available_databases",
    "execute_query",
    "execution_accuracy",
    "results_match",
    "validate_execution_data",
]

# Как часто (в инструкциях виртуальной машины sqlite) проверяется дедлайн.
_PROGRESS_STEP = 1000

_SQL_TOKENS = re.compile(
    r"--[^\n]*(?:\n|$)|/\*[\s\S]*?(?:\*/|$)|'(?:''|[^'])*'|"
    r'"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[\w$]+|[^\s]',
)


def _outer_order_by(query: str) -> bool:
    depth = 0
    previous = ""
    for match in _SQL_TOKENS.finditer(query):
        token = match.group()
        if token.startswith(("--", "/*")):
            continue
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and previous == "order" and token.lower() == "by":
            return True
        previous = token.lower() if depth == 0 else ""
    return False


class EvaluationDataError(RuntimeError):
    """Данные не позволяют достоверно вычислить Execution Accuracy."""


@dataclass(frozen=True)
class ExecutionOutcome:
    rows: list[tuple] | None
    failed: bool
    data_error: bool = False


def execute_query(db_path: Path, query: str, timeout: float = 30.0) -> ExecutionOutcome:
    if not Path(db_path).is_file():
        return ExecutionOutcome(None, True, data_error=True)

    connection = None
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout)
        connection.text_factory = lambda value: value.decode("utf-8", errors="replace")
        # EA выполняется на одной базе: ATTACH — не запрос к целевой базе и
        # может выдать тот же SQLITE_CANTOPEN, что и её недоступность.
        connection.set_authorizer(
            lambda action, _arg1, _arg2, _db, _trigger: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ATTACH else sqlite3.SQLITE_OK
            )
        )
        # `timeout` в connect() — лишь ожидание блокировки файла, а не время
        # исполнения: декартово произведение или бесконечный рекурсивный CTE из
        # ответа модели повесили бы оценку. Поэтому тот же `timeout` служит ещё и
        # дедлайном исполнения: обработчик прогресса вызывается каждые
        # _PROGRESS_STEP инструкций виртуальной машины sqlite и при истечении
        # дедлайна возвращает ненулевое значение — запрос прерывается ошибкой
        # `interrupted`, которая ниже превращается в обычный промах.
        deadline = time.monotonic() + timeout
        connection.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0, _PROGRESS_STEP
        )
        return ExecutionOutcome(connection.execute(query).fetchall(), False)
    except sqlite3.Error as error:
        # SQLite сообщает основной код в младшем байте расширенного кода.
        # Ошибки SQL модели (включая READONLY и INTERRUPT) остаются промахом.
        code = getattr(error, "sqlite_errorcode", 0) & 0xFF
        data_error = code in {
            sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
            sqlite3.SQLITE_IOERR, sqlite3.SQLITE_PERM, sqlite3.SQLITE_BUSY,
        }
        return ExecutionOutcome(None, True, data_error=data_error)
    except OSError:
        return ExecutionOutcome(None, True, data_error=True)
    except Exception:  # noqa: BLE001 — некорректный запрос модели считается промахом
        return ExecutionOutcome(None, True)
    finally:
        if connection is not None:
            connection.set_progress_handler(None, 0)
            connection.close()


def count_available_databases(
    root: Path, layout: DatasetLayout, db_ids: Iterable[str]
) -> int:
    """Считает, для скольких уникальных `db_id` на диске нашёлся файл базы.

    Используется вместо проверки одного произвольного `db_id`
    (`database_path(root, layout, db_ids[0]).is_file()`): у Spider/PAUQ
    отложенная выборка ссылается на много разных баз, и наличие файла для
    первого примера ничего не говорит об остальных.
    """
    return sum(1 for db_id in set(db_ids) if database_path(root, layout, db_id).is_file())


def results_match(
    gold: ExecutionOutcome, predicted: ExecutionOutcome, order_matters: bool
) -> bool:
    if gold.failed or predicted.failed:
        return False
    if order_matters:
        return gold.rows == predicted.rows
    return Counter(gold.rows) == Counter(predicted.rows)


def validate_execution_data(
    gold: list[str], db_ids: list[str], root: Path, layout: DatasetLayout
) -> None:
    if len(gold) != len(db_ids):
        raise ValueError("длины эталонов и баз не совпадают")
    for query, db_id in zip(gold, db_ids, strict=True):
        database = database_path(root, layout, db_id)
        if not database.is_file():
            raise EvaluationDataError(f"{db_id}: файл базы отсутствует: {database}")
        if execute_query(database, query).failed:
            raise EvaluationDataError(f"{db_id}: ошибка исполнения эталона или чтения базы: {database}")


def execution_accuracy(
    gold: list[str],
    predicted: list[str],
    db_ids: list[str],
    root: Path,
    layout: DatasetLayout,
) -> float:
    if not (len(gold) == len(predicted) == len(db_ids)):
        raise ValueError(
            f"длины не совпадают: эталонов {len(gold)}, предсказаний {len(predicted)}, "
            f"баз {len(db_ids)}"
        )
    if not gold:
        return 0.0

    matched = 0
    for gold_query, predicted_query, db_id in zip(gold, predicted, db_ids, strict=True):
        database = database_path(root, layout, db_id)
        order_matters = _outer_order_by(gold_query)
        gold_result = execute_query(database, gold_query)
        if gold_result.failed:
            raise EvaluationDataError(f"{db_id}: ошибка исполнения эталона или чтения базы: {database}")
        predicted_result = execute_query(database, predicted_query)
        if predicted_result.data_error:
            raise EvaluationDataError(f"{db_id}: ошибка чтения базы: {database}")
        matched += int(results_match(gold_result, predicted_result, order_matters))
    return matched / len(gold)
