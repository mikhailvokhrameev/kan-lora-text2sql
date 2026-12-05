"""Чтение наборов Spider и PAUQ.

Оба набора читаются одним кодом. Различий между их файлами два, и оба сведены
в `DatasetLayout` (`kanlora.data.spider`), а не разбросаны по двум читателям:
имена файлов (`train_file`/`eval_file`/`tables_file`) и форма полей
`question`/`query` — плоская строка у Spider, двуязычный словарь
`{"en": ..., "ru": ...}` у PAUQ (`text_field_language`). Второй читатель
означал бы второе место, где предобработка способна незаметно разойтись
между наборами, а сравнение Spider с PAUQ строится ровно на том, что
предобработка у них одна.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from kanlora.data.pauq import PAUQ_LAYOUT
from kanlora.data.schema import DatabaseSchema, load_schemas
from kanlora.data.spider import SPIDER_LAYOUT, DatasetLayout
from kanlora.sql import normalize_sql_whitespace

__all__ = [
    "LAYOUTS",
    "DatasetLayout",
    "Text2SqlExample",
    "database_path",
    "load_dataset_schemas",
    "load_examples",
    "subsample",
    "validation_subsample",
]

Split = Literal["train", "eval"]


@dataclass(frozen=True)
class Text2SqlExample:
    db_id: str
    question: str
    query: str


def _split_file(layout: DatasetLayout, split: Split) -> str:
    return {"train": layout.train_file, "eval": layout.eval_file}[split]


def _text_field(entry: dict, key: str, layout: DatasetLayout) -> str:
    """Достаёт `question`/`query` независимо от того, плоская это строка или
    двуязычный словарь `{"en": ..., "ru": ...}` (PAUQ, см. `data/pauq.py`)."""
    value = entry[key]
    return value[layout.text_field_language] if layout.text_field_language else value


def load_examples(root: Path, layout: DatasetLayout, split: Split) -> list[Text2SqlExample]:
    path = Path(root) / _split_file(layout, split)
    if not path.is_file():
        raise FileNotFoundError(f"файл разбиения не найден: {path}")

    entries = json.loads(path.read_text(encoding="utf-8"))
    return [
        Text2SqlExample(
            db_id=entry["db_id"],
            question=_text_field(entry, "question", layout).strip(),
            query=normalize_sql_whitespace(_text_field(entry, "query", layout)),
        )
        for entry in entries
    ]


def load_dataset_schemas(root: Path, layout: DatasetLayout) -> dict[str, DatabaseSchema]:
    return load_schemas(Path(root) / layout.tables_file)


def database_path(root: Path, layout: DatasetLayout, db_id: str) -> Path:
    return Path(root) / layout.database_dir / db_id / f"{db_id}.sqlite"


def subsample(examples: list[Text2SqlExample], size: int, seed: int) -> list[Text2SqlExample]:
    """Урезание обучающей выборки с сохранением исходного порядка.

    Зерно здесь — зерно выборки, а не зерно обучения: выборка обязана быть
    одной и той же для всех трёх методов и всех трёх зёрен обучения, иначе
    разница между методами частично объяснялась бы разными данными.
    """
    indices, _ = select_indices(len(examples), size, 0, seed)
    return [examples[index] for index in indices]


def select_indices(total: int, train_size: int, validation_size: int, seed: int) -> tuple[list[int], list[int]]:
    if train_size >= total:
        return list(range(total)), []
    train = sorted(random.Random(seed).sample(range(total), train_size))
    taken = set(train)
    remaining = [index for index in range(total) if index not in taken]
    if validation_size < len(remaining):
        remaining = sorted(random.Random(seed).sample(remaining, validation_size))
    return train, remaining


def validation_subsample(
    examples: list[Text2SqlExample], train_size: int, size: int, seed: int
) -> list[Text2SqlExample]:
    """Выбирает валидацию из оставшихся примеров train."""
    _, indices = select_indices(len(examples), train_size, size, seed)
    return [examples[index] for index in indices]


LAYOUTS: dict[str, DatasetLayout] = {"spider": SPIDER_LAYOUT, "pauq": PAUQ_LAYOUT}
