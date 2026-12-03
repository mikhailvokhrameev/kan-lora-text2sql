"""Проверки загрузки наборов.

Spider и PAUQ читаются одним кодом. Здесь закрепляется, что этот код
преобразует примеры одинаково и что урезание выборки воспроизводимо: размер
обучающей выборки урезан до 2500, и все три метода обязаны видеть ровно одни
и те же примеры.
"""

import json
from pathlib import Path

import pytest

from kanlora.data.loaders import (
    LAYOUTS,
    DatasetLayout,
    Text2SqlExample,
    database_path,
    load_dataset_schemas,
    load_examples,
    subsample,
    validation_subsample,
)
from kanlora.data.pauq import PAUQ_LAYOUT
from kanlora.data.spider import SPIDER_LAYOUT

ROOT = Path(__file__).parent / "fixtures" / "spider_mini"
PAUQ_ROOT = Path(__file__).parent / "fixtures" / "pauq_mini"


def test_train_split_is_read(tmp_path: Path) -> None:
    examples = load_examples(ROOT, SPIDER_LAYOUT, "train")
    assert len(examples) == 4
    assert examples[0] == Text2SqlExample(
        db_id="concert_singer",
        question="How many singers are there?",
        query="SELECT count(*) FROM singer",
    )


def test_eval_split_is_read() -> None:
    assert len(load_examples(ROOT, SPIDER_LAYOUT, "eval")) == 1


def test_load_examples_preserves_whitespace_inside_sql_literals(tmp_path: Path) -> None:
    row = {
        "db_id": "concert_singer",
        "question": "Which singers match?",
        "query": "  SELECT\n  name FROM singer WHERE name = 'O''Brien  Jr.';  ",
    }
    (tmp_path / SPIDER_LAYOUT.train_file).write_text(json.dumps([row]), encoding="utf-8")

    [example] = load_examples(tmp_path, SPIDER_LAYOUT, "train")

    assert example.query == "SELECT name FROM singer WHERE name = 'O''Brien  Jr.';"


def test_unknown_split_is_rejected() -> None:
    with pytest.raises(KeyError):
        load_examples(ROOT, SPIDER_LAYOUT, "test")


def test_missing_file_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_spider.json"):
        load_examples(tmp_path, SPIDER_LAYOUT, "train")


def test_schemas_come_from_the_same_root() -> None:
    schemas = load_dataset_schemas(ROOT, SPIDER_LAYOUT)
    assert set(schemas) == {"concert_singer", "pets_1"}


def test_every_example_has_a_schema() -> None:
    """Пример без схемы дал бы пустой промпт и тихо испортил бы метрику."""
    schemas = load_dataset_schemas(ROOT, SPIDER_LAYOUT)
    for split in ("train", "eval"):
        for example in load_examples(ROOT, SPIDER_LAYOUT, split):
            assert example.db_id in schemas


def test_database_path_follows_the_layout() -> None:
    path = database_path(ROOT, SPIDER_LAYOUT, "pets_1")
    assert path == ROOT / "database" / "pets_1" / "pets_1.sqlite"


def test_layouts_are_registered_under_dataset_names() -> None:
    assert LAYOUTS["spider"] is SPIDER_LAYOUT
    assert LAYOUTS["pauq"] is PAUQ_LAYOUT


def test_layouts_differ_only_in_file_names() -> None:
    """Оба набора читаются одним кодом — различие сведено к именам файлов."""
    assert isinstance(PAUQ_LAYOUT, DatasetLayout)
    assert SPIDER_LAYOUT.database_dir == PAUQ_LAYOUT.database_dir == "database"
    assert SPIDER_LAYOUT.train_file != PAUQ_LAYOUT.train_file


def test_subsample_is_reproducible() -> None:
    examples = load_examples(ROOT, SPIDER_LAYOUT, "train")
    assert subsample(examples, 3, seed=0) == subsample(examples, 3, seed=0)


def test_subsample_does_not_depend_on_the_training_seed() -> None:
    """Все три метода и все зёрна обучения видят одну и ту же выборку.

    Иначе разница между методами частично объяснялась бы разной выборкой,
    и вывод о методе стал бы недоказуемым.
    """
    examples = load_examples(ROOT, SPIDER_LAYOUT, "train")
    assert subsample(examples, 3, seed=0) != subsample(examples, 3, seed=1)


def test_subsample_keeps_everything_when_size_exceeds_the_set() -> None:
    examples = load_examples(ROOT, SPIDER_LAYOUT, "train")
    assert subsample(examples, 100, seed=0) == examples


def _numbered_examples(count: int) -> list[Text2SqlExample]:
    return [Text2SqlExample(db_id="db", question=f"q{i}", query=f"SELECT {i}") for i in range(count)]


def test_validation_subsample_does_not_overlap_the_training_subsample() -> None:
    """Валидационная функция потерь честна, только если её примеров не было в обучении."""
    examples = _numbered_examples(50)
    training = subsample(examples, 20, seed=7)
    validation = validation_subsample(examples, train_size=20, size=10, seed=7)

    assert len(validation) == 10
    assert not set(validation) & set(training)


def test_validation_subsample_is_reproducible_and_leaves_training_untouched() -> None:
    """Та же обучающая подвыборка, что и без валидации: методика обучения не меняется."""
    examples = _numbered_examples(50)
    before = subsample(examples, 20, seed=7)

    first = validation_subsample(examples, train_size=20, size=10, seed=7)
    assert first == validation_subsample(examples, train_size=20, size=10, seed=7)
    assert subsample(examples, 20, seed=7) == before


def test_validation_subsample_takes_what_is_left_when_short() -> None:
    examples = _numbered_examples(25)
    validation = validation_subsample(examples, train_size=20, size=10, seed=7)
    assert len(validation) == 5
    assert not set(validation) & set(subsample(examples, 20, seed=7))
    assert validation_subsample(examples, train_size=25, size=10, seed=7) == []


def test_pauq_examples_read_the_russian_side_of_bilingual_fields() -> None:
    """PAUQ хранит question/query как {"en": ..., "ru": ...}, а не плоской строкой.

    Проект адаптирует модель под русскоязычный текст-в-SQL, поэтому читатель
    обязан брать русскую сторону, а не английский оригинал Spider, из которого
    PAUQ выведен.
    """
    examples = load_examples(PAUQ_ROOT, PAUQ_LAYOUT, "train")
    assert examples[0] == Text2SqlExample(
        db_id="concert_singer",
        question="Сколько всего певцов?",
        query="SELECT count(*) FROM singer;",
    )


def test_pauq_eval_split_is_read() -> None:
    examples = load_examples(PAUQ_ROOT, PAUQ_LAYOUT, "eval")
    assert len(examples) == 1
    assert examples[0].question == "Какой стадион самый большой?"


def test_indices_match_existing_selection() -> None:
    from kanlora.data.loaders import select_indices

    examples = list(range(25))
    import random

    for size in (3, 20, 25, 30):
        train, validation = select_indices(len(examples), size, 10, 7)
        expected_train = (sorted(random.Random(7).sample(range(25), size))
                          if size < 25 else list(range(25)))
        remaining = [i for i in range(25) if i not in expected_train]
        expected_validation = (sorted(random.Random(7).sample(remaining, 10))
                               if len(remaining) > 10 else remaining)
        assert train == expected_train
        assert validation == expected_validation
        assert subsample(examples, size, 7) == expected_train
        assert validation_subsample(examples, size, 10, 7) == expected_validation
        assert not set(train) & set(validation)
        assert train == sorted(train) and validation == sorted(validation)
