"""Конфигурация одного прогона.

Заморожена целиком и попадает в карточку результата дословно: воспроизводимость
держится на том, что по карточке прогон восстанавливается без обращения
к истории команд.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml

from kanlora.adapters.base import AdapterConfig
from kanlora.train.loop import TrainConfig
from kanlora.train.optimizers import OptimizerConfig

__all__ = ["METHODS", "ExperimentConfig", "apply_overrides", "config_to_dict", "load_config"]

# `none` — базовая точка: Qwen2.5-Coder-Instruct без адаптера, без обучения,
# только оценка тем же путём (промпты, усечение, генерация), что и у обученных
# методов. Без неё не видно, дало ли дообучение что-то вообще.
METHODS = ("none", "lora", "dora", "kan_lora")


@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str
    model_revision: str
    run_kind: str
    data_root: str
    method: str
    dataset: str
    seed: int
    train_subset: int
    subsample_seed: int
    # Валидация — примеры train вне обучающей подвыборки, то же subsample_seed.
    validation_size: int
    max_length: int
    eval_limit: int | None
    eval_batch_size: int
    max_new_tokens: int
    adapter: AdapterConfig
    train: TrainConfig
    optimizer: OptimizerConfig
    epoch_selection: str | None = None

    def __post_init__(self) -> None:
        import re
        if not re.fullmatch(r"[0-9a-f]{40}", self.model_revision):
            raise ValueError("model_revision должен быть полным SHA коммита")
        if self.run_kind not in ("smoke", "pilot", "final"):
            raise ValueError("неизвестный run_kind")
        if self.epoch_selection not in (None, "validation_ea"):
            raise ValueError("неизвестный режим выбора эпохи")
        if self.epoch_selection == "validation_ea" and (self.method == "none" or self.validation_size <= 0):
            raise ValueError("выбор эпохи требует адаптер и валидационную подвыборку")
        if self.method not in METHODS:
            raise ValueError(f"method={self.method!r}: допустимы {', '.join(METHODS)}")


def load_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(
        model_name=raw["model_name"],
        model_revision=raw["model_revision"],
        run_kind=raw["run_kind"],
        data_root=raw["data_root"],
        method=raw["method"],
        dataset=raw["dataset"],
        seed=raw["seed"],
        train_subset=raw["train_subset"],
        subsample_seed=raw["subsample_seed"],
        validation_size=raw["validation_size"],
        max_length=raw["max_length"],
        eval_limit=raw["eval_limit"],
        eval_batch_size=raw["eval_batch_size"],
        max_new_tokens=raw["max_new_tokens"],
        adapter=AdapterConfig(**raw["adapter"]),
        train=TrainConfig(seed=raw["seed"], **raw["train"]),
        optimizer=OptimizerConfig(**raw["optimizer"]),
        epoch_selection=raw.get("epoch_selection"),
    )


def apply_overrides(
    config: ExperimentConfig,
    *,
    method: str | None = None,
    run_kind: str | None = None,
    dataset: str | None = None,
    seed: int | None = None,
    train_subset: int | None = None,
    eval_limit: int | None = None,
) -> ExperimentConfig:
    """Накладывает ключи командной строки. None означает «не трогать»."""
    updated = config
    if run_kind is not None:
        updated = replace(updated, run_kind=run_kind)
    if method is not None:
        updated = replace(updated, method=method)
    if dataset is not None:
        updated = replace(updated, dataset=dataset)
    if seed is not None:
        updated = replace(updated, seed=seed, train=replace(updated.train, seed=seed))
    if train_subset is not None:
        updated = replace(updated, train_subset=train_subset)
    if eval_limit is not None:
        updated = replace(updated, eval_limit=eval_limit)
    return updated


def config_to_dict(config: ExperimentConfig) -> dict:
    data = asdict(config)
    if config.epoch_selection is None:
        data.pop("epoch_selection")
    data["train"].pop("seed", None)  # зерно живёт на верхнем уровне
    return data
