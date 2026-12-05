# Данные: схема БД и загрузчики Spider/PAUQ

**Модули:** `src/kanlora/data/schema.py`, `src/kanlora/data/loaders.py`,
`src/kanlora/data/spider.py`, `src/kanlora/data/pauq.py`
**Тесты:** `tests/data/test_schema.py`, `tests/data/test_loaders.py`

## Зачем один загрузчик на оба набора

Spider и PAUQ хранятся в списках объектов с общим костяком (`db_id`,
`question`, `query`) и общим форматом `tables.json`, но расходятся в двух
местах: именах файлов разбиений и форме полей `question`/`query` — у Spider
это плоская строка, у PAUQ (реально проверено по репозиторию
`ai-spiderweb/pauq`) — двуязычный словарь `{"en": ..., "ru": ...}`, потому
что PAUQ — переведённый и локализованный на русский Spider, а не независимый
набор. Оба различия сведены в один датакласс `DatasetLayout`, а не
разбросаны по двум читателям: логика чтения и предобработки — одна функция
`load_examples`, а `spider.py` и `pauq.py` содержат только раскладку.
Второй, независимый загрузчик означал бы второе место, где преобразование
примера в `Text2SqlExample` может незаметно разойтись между наборами, — а
именно это расхождение предобработки и обесценило бы сравнение Spider с
PAUQ, ради которого набор PAUQ вообще привлечён.

## Сериализация схемы (`schema.py`)

- `Table(name: str, columns: tuple[str, ...])`, `DatabaseSchema(db_id: str, tables: tuple[Table, ...])`
  — замороженные (`frozen=True`) датаклассы, поэтому хешируемы и не могут
  быть случайно изменены в середине прогона.
- `load_schemas(tables_json: Path) -> dict[str, DatabaseSchema]` — читает
  `tables.json` формата Spider. Столбец `*` (служебный, `table_index == -1`,
  относится ко всей базе, а не к конкретной таблице) отбрасывается при
  разборе — он не несёт информации для промпта. Порядок таблиц и столбцов
  внутри таблицы берётся из порядка в исходном JSON и не зависит от порядка
  обхода промежуточных словарей.
- `serialize_schema(schema: DatabaseSchema) -> str` — одна строка вида
  `table: col, col | table: col`. Формат зафиксирован и одинаков для всех
  прогонов всех трёх методов: он идёт прямо в промпт модели (см.
  [`collate.md`](collate.md)), и его изменение задним числом
  обесценило бы уже полученные результаты.

`load_schemas` — единственное место в проекте, которое разбирает
`table_names_original`/`column_names_original` из `tables.json`. Модуль
Exact Match (`src/kanlora/eval/exact_match.py`, `docs/exact_match.md`) раньше
делал это независимо вторым разбором того же файла — теперь он строит свой
словарь схемы (`{имя_таблицы_в_нижнем_регистре: [столбцы_в_нижнем_регистре]}`
под вендоренный `process_sql.Schema`) поверх `load_schemas`, только меняя
регистр имён. Два места, читающие один и тот же формат независимо, могли
незаметно разойтись при изменении одного из них — например, в трактовке
служебного столбца `*` — а расхождение схемы тихо испортило бы либо промпт,
либо посчитанный Exact Match, не выдав ошибки.

## Раскладки наборов (`spider.py`, `pauq.py`)

```python
@dataclass(frozen=True)
class DatasetLayout:
    train_file: str
    eval_file: str
    tables_file: str
    database_dir: str
    text_field_language: str | None = None
```

Замороженный датакласс с раскладкой одного набора. Объявлен в `spider.py`, а
не в `loaders.py`: `loaders.py` использует готовые раскладки
`SPIDER_LAYOUT`/`PAUQ_LAYOUT` для реестра `LAYOUTS`, а `pauq.py` использует
сам класс `DatasetLayout` — объявление датакласса в `loaders.py` создало бы
цикл импортов (`loaders → spider/pauq → loaders`). Решение — держать
`DatasetLayout` там, где он нужен раньше всего по смыслу (раскладка Spider
как опорная), и импортировать его оттуда в `pauq.py`.

```python
SPIDER_LAYOUT = DatasetLayout(
    train_file="train_spider.json", eval_file="dev.json",
    tables_file="tables.json", database_dir="database",
)
PAUQ_LAYOUT = DatasetLayout(
    train_file="pauq_train.json", eval_file="pauq_dev.json",
    tables_file="tables.json", database_dir="database",
    text_field_language="ru",
)
```

Оба поля раскладки PAUQ проверены напрямую по репозиторию
`github.com/ai-spiderweb/pauq` (каталог `dataset/`), а не взяты из
первоначального предположения плана (`pauq_xsp_train.json`/
`pauq_xsp_test.json` — таких файлов в репозитории нет): реальные файлы —
`dataset/pauq_train.json` (8800 примеров), `dataset/pauq_dev.json`
(1076 примеров), `dataset/tables.json`, при распаковке в `data/pauq/` без
префикса `dataset/`. Второе разбиение того же репозитория (`zero_return_*`)
не подключается, чтобы не плодить вариантов методологии. Файлы баз данных в
самом git-репозитории отсутствуют — они распространяются отдельным архивом,
на который ссылается README репозитория.

`text_field_language="ru"` — единственное отличие раскладки PAUQ от Spider
помимо имён файлов: в PAUQ `question` и `query` (и `sql`) хранятся не
плоской строкой, а двуязычным словарём `{"en": ..., "ru": ...}`, потому что
PAUQ — это Spider, переведённый и локализованный на русский. `load_examples`
использует это поле, чтобы выбрать русскую сторону (см. ниже); при
`text_field_language is None` поле читается как плоская строка, как раньше.

## Чтение примеров (`loaders.py`)

`Text2SqlExample(db_id: str, question: str, query: str)` — замороженный
датакласс одного примера.

`load_examples(root: Path, layout: DatasetLayout, split: Literal["train", "eval"]) -> list[Text2SqlExample]`:

- путь к файлу — `root / layout.train_file` или `root / layout.eval_file`
  в зависимости от `split`; неизвестное значение `split` (не `"train"` и не
  `"eval"`) роняет `KeyError` при обращении к внутреннему словарю
  `_split_file`, а не проходит молча;
- отсутствующий файл роняет `FileNotFoundError` с именем файла в тексте
  ошибки (`match="train_spider.json"` и подобные проверяются в тестах) —
  так опечатка в пути к данным обнаруживается сразу, а не после часа
  обучения на пустой выборке;
- значения `question`/`query` сначала проходят через `_text_field(entry, key,
  layout)`: если `layout.text_field_language` задан (PAUQ), берётся
  `entry[key][layout.text_field_language]`, иначе (Spider) — сама строка
  `entry[key]`. Это единственное место во всём читателе, которое знает про
  двуязычную форму полей PAUQ;
- `question` обрезается по краям (`str.strip()`). В `query` последовательности
  пробельных символов вне одинарных и двойных кавычек сжимаются до одного
  пробела. Внутри кавычек содержимое сохраняется дословно. Точки с запятой
  в исходных запросах сохраняются.

Прежний загрузчик сжимал пробелы внутри SQL-литералов. На локальных данных
исправление меняет семь строк Spider train, включая три примера в принятой
обучающей подвыборке. Обе dev-выборки и PAUQ train дают прежние строки SQL.
Для оценки влияния требуется повторно обучить три адаптера на Spider.
Для единой матрицы на новой ревизии запустите все восемь ячеек по
[зафиксированным условиям](experiment-runner.md#зафиксированные-условия-итоговой-матрицы).

`load_dataset_schemas(root: Path, layout: DatasetLayout) -> dict[str, DatabaseSchema]`
— тонкая обёртка над `schema.load_schemas(root / layout.tables_file)`;
существует, чтобы вызывающий код не собирал путь к `tables.json` вручную и
не дублировал раскладку.

`database_path(root: Path, layout: DatasetLayout, db_id: str) -> Path` —
`root / layout.database_dir / db_id / f"{db_id}.sqlite"`. Единая точка,
которой пользуется Execution Accuracy ([`execution.md`](execution.md)),
чтобы путь к базе не собирался наново в каждом месте, где он нужен.

`LAYOUTS: dict[str, DatasetLayout] = {"spider": SPIDER_LAYOUT, "pauq": PAUQ_LAYOUT}`
— реестр по имени набора из конфигурации прогона.

## Воспроизводимое урезание выборки (`subsample`)

```python
def subsample(examples: list[Text2SqlExample], size: int, seed: int) -> list[Text2SqlExample]
```

Если `size >= len(examples)`, возвращается копия всей выборки без
изменений. Иначе выбирается `size` индексов через
`random.Random(seed).sample(...)`, индексы сортируются, и результат
собирается в исходном порядке файла.

Важное разграничение: `seed` здесь — **зерно выборки**, отдельное от
**зерна обучения** (`0, 1, 2` по методологии проекта). Обучающая выборка
урезается до фиксированного размера (2500 примеров по глобальным
ограничениям плана) один раз, одним и тем же `seed`, и это урезание обязано
быть одинаковым для LoRA, DoRA и KAN-LoRA и для всех трёх зёрен обучения —
иначе разница в качестве между методами частично объяснялась бы тем, что
они обучались на разных примерах, а не разными адаптерами, и сравнение
потеряло бы доказательную силу. Поэтому `subsample` детерминирована по
`(examples, size, seed)` и не зависит ни от какого глобального генератора
случайных чисел.

## Валидационная выборка (`validation_subsample`)

```python
def validation_subsample(
    examples: list[Text2SqlExample], train_size: int, size: int, seed: int
) -> list[Text2SqlExample]
```

Отдельной валидационной выборки в Spider и PAUQ нет, а dev служит тестовой
(на ней считаются Exact Match и Execution Accuracy), поэтому подбирать
что-либо по dev нельзя (учебник, §3.7). Валидация берётся из train: из
примеров, **не вошедших** в обучающую подвыборку.

Алгоритм:

1. Если `train_size >= len(examples)`, вся train уже обучающая, и
   возвращается пустой список (валидационная функция потерь не считается).
2. Индексы обучающей подвыборки восстанавливаются тем же вызовом
   `random.Random(seed).sample(range(len(examples)), train_size)`, что и в
   `subsample`. Отдельного состояния нет: обучающая подвыборка совпадает с
   той, что была до появления валидации, и методика обучения не меняется.
3. Из оставшихся индексов выбирается `size` штук через
   `random.Random(seed).sample(...)` (то же `subsample_seed`), индексы
   сортируются; если оставшихся меньше `size`, берутся все.

Размер задаётся в конфигурации полем `validation_size` (200 в `base.yaml`
и `smoke.yaml`). Выборка одна для всех методов и всех зёрен обучения — по
той же причине, что и обучающая подвыборка.

## Проверенные инварианты

- `load_schemas` группирует столбцы по таблицам в порядке исходного файла
  и отбрасывает служебный столбец `*` (`test_columns_are_grouped_by_table`,
  `test_service_column_is_dropped`).
- Формат `serialize_schema` закреплён буквально и детерминирован
  относительно повторной загрузки того же файла
  (`test_serialized_format_is_frozen`, `test_serialization_is_deterministic`).
- `DatabaseSchema` хешируем (`test_schema_is_hashable`) — защита от случайной
  правки схемы в середине прогона на уровне типов, а не только по конвенции.
- `load_examples` читает оба разбиения (`test_train_split_is_read`,
  `test_eval_split_is_read`), падает `KeyError` на неизвестном разбиении
  (`test_unknown_split_is_rejected`) и `FileNotFoundError` с именем файла в
  сообщении на отсутствующем файле (`test_missing_file_names_the_path`).
- У каждого примера есть схема соответствующей базы
  (`test_every_example_has_a_schema`) — пример без схемы дал бы пустой
  промпт и тихо испортил бы метрику ниже по пайплайну.
- `SPIDER_LAYOUT` и `PAUQ_LAYOUT` — раскладки одного типа `DatasetLayout`,
  оба зарегистрированы в `LAYOUTS` под своими именами
  (`test_layouts_are_registered_under_dataset_names`,
  `test_layouts_differ_only_in_file_names`).
- `load_examples` с `PAUQ_LAYOUT` берёт русскую сторону двуязычных полей
  `question`/`query`, а не английский оригинал Spider, из которого PAUQ
  выведен (`test_pauq_examples_read_the_russian_side_of_bilingual_fields`,
  `test_pauq_eval_split_is_read`).
- `subsample` детерминирована по `seed`
  (`test_subsample_is_reproducible`), разные `seed` дают разные подвыборки
  (`test_subsample_does_not_depend_on_the_training_seed`), а запрошенный
  размер, превышающий выборку, возвращает выборку целиком
  (`test_subsample_keeps_everything_when_size_exceeds_the_set`).
- Валидационная выборка не пересекается с обучающей подвыборкой
  (`test_validation_subsample_does_not_overlap_the_training_subsample`),
  воспроизводима и не меняет обучающую подвыборку
  (`test_validation_subsample_is_reproducible_and_leaves_training_untouched`),
  а при нехватке примеров берёт все оставшиеся
  (`test_validation_subsample_takes_what_is_left_when_short`).

## За пределами модуля

Чтение баз данных SQLite для Execution Accuracy описано в
[`execution.md`](execution.md); `database_path` только строит путь, ничего
не открывает.

Промпт, токенизация и маска функции потерь по SQL, соединяющие
`Text2SqlExample` и `DatabaseSchema` в вход модели, реализованы отдельно —
см. `docs/collate.md` (`src/kanlora/data/collate.py`).

### Происхождение данных

Карточка содержит исходные индексы train, validation и dev: отбор train и
validation сохраняет прежний порядок, а dev использует полный набор либо его
префикс при smoke. В provenance записываются SHA-256 использованных JSON и
каждой SQLite оценочных примеров; отсутствующий файл обозначен `null`. Для
базовой модели train не читается и его хэш не записывается. Это фиксирует
состав входа, но не заменяет проверку полноты баз данных.
