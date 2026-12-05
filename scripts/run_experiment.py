# scripts/run_experiment.py
"""Один прогон целиком: обучение -> оценка -> карточка результата.

`--method none` — базовая модель без адаптера: адаптеры не внедряются,
обучения нет, сразу оценка тем же путём, что и у обученных методов.

Эта же команда без изменений запускает и проверку на 200 примерах, и полный
прогон. Отдельного «настоящего» пути запуска не существует: иначе проверенным
оказался бы не тот код, который считает результаты.

Примеры:
    python scripts/run_experiment.py --config configs/smoke.yaml
    python scripts/run_experiment.py --config configs/base.yaml --method kan_lora \
        --dataset pauq --seed 2
    python scripts/run_experiment.py --config configs/base.yaml --method none
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.hub import cached_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kanlora.adapters.inject import inject_adapters
from kanlora.artifacts import new_run_id, reserve_run_directory, save_adapter, write_predictions
from kanlora.config import METHODS, apply_overrides, load_config
from kanlora.data.collate import Collator, build_dataset, build_prompts
from kanlora.data.loaders import (
    LAYOUTS,
    database_path,
    load_dataset_schemas,
    load_examples,
    select_indices,
)
from kanlora.eval.exact_match import exact_match_by_hardness
from kanlora.eval.execution import EvaluationDataError, execution_accuracy, validate_execution_data
from kanlora.eval.generate import count_truncated_prompts, generate_sql
from kanlora.provenance import collect_provenance, require_clean_tracked_tree
from kanlora.results import build_result_card, write_result_card
from kanlora.train.loop import set_seed, train


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Один прогон эксперимента")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--method", choices=METHODS, help="none — базовая модель без адаптера, только оценка"
    )
    parser.add_argument("--run-kind", choices=["smoke", "pilot", "final"])
    parser.add_argument("--dataset", choices=["spider", "pauq"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--select-epoch-by-ea", dest="epoch_selection", action="store_const",
                        const="validation_ea")
    parser.add_argument("--train-subset", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("results/v2"))
    return parser.parse_args()


def adapt_and_train(
    config, model, tokenizer, train_examples, schemas, device, validation_examples=(),
):
    """Внедряет адаптеры и обучает; возвращает (injection, report, truncated).

    Валидационные примеры кодируются тем же `build_dataset`, что и обучающие;
    их усечённые промпты в счётчик `truncated` не входят.

    Для `method: none` ничего не делает: модель остаётся исходной, обучаемых
    параметров, отчёта обучения и счётчика усечённых обучающих промптов нет
    (None — «не применимо», в карточке null).
    """
    if config.method == "none":
        total = sum(parameter.numel() for parameter in model.parameters())
        print(f"базовая модель без адаптера: параметров {total}, обучения нет")
        return {"trainable_parameters": None, "total_parameters": total, "replaced": []}, None, None

    injection = inject_adapters(model, config.method, config.adapter)
    print(
        f"обучаемых параметров: {injection.trainable_parameters} "
        f"из {injection.total_parameters}, затронуто слоёв: {len(injection.replaced)}"
    )

    dataset, truncated = build_dataset(train_examples, schemas, tokenizer, config.max_length)
    if truncated:
        print(f"внимание: усечено промптов: {truncated} из {len(dataset)}")

    validation_dataset, _ = build_dataset(
        list(validation_examples), schemas, tokenizer, config.max_length
    )

    checkpoints = {}

    @torch.no_grad()
    def snapshot(epoch):
        checkpoints[epoch] = {name: p.detach().to(device="cpu", copy=True)
                              for name, p in model.named_parameters() if p.requires_grad}

    report = train(
        model=model,
        dataset=dataset,
        collator=Collator(pad_token_id=tokenizer.pad_token_id),
        optimizer_config=config.optimizer,
        train_config=config.train,
        device=device,
        validation_dataset=validation_dataset,
        on_epoch_end=snapshot if config.epoch_selection else None,
    )
    injection_info = {
        "trainable_parameters": injection.trainable_parameters,
        "total_parameters": injection.total_parameters,
        "replaced": list(injection.replaced),
    }
    if config.epoch_selection:
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        injection_info["epoch_selection"] = select_checkpoint(
            config, model, tokenizer, schemas, device, validation_examples, parameters, checkpoints
        )
    return injection_info, report, truncated


def select_checkpoint(config, model, tokenizer, schemas, device, examples, parameters, checkpoints):
    prompts = build_prompts(examples, schemas, tokenizer)
    gold = [example.query for example in examples]
    db_ids = [example.db_id for example in examples]
    root = Path(config.data_root) / config.dataset
    layout = LAYOUTS[config.dataset]

    @torch.no_grad()
    def restore(epoch):
        for name, parameter in parameters.items():
            parameter.copy_(checkpoints[epoch][name])

    scores = []
    for epoch in sorted(checkpoints):
        restore(epoch)
        predicted = generate_sql(
            model, tokenizer, prompts, device=device, batch_size=config.eval_batch_size,
            max_new_tokens=config.max_new_tokens, max_length=config.max_length,
        )
        score = execution_accuracy(gold, predicted, db_ids, root, layout)
        scores.append({"epoch": epoch, "execution_accuracy": score})
    best = max(scores, key=lambda item: (item["execution_accuracy"], -item["epoch"]))
    restore(best["epoch"])
    return {"selected_epoch": best["epoch"], "candidates": scores}


def validate_run(config, device, eval_examples=None):
    if config.run_kind != "final":
        return
    if device.type != "cuda" or "GTX 1080 Ti" not in torch.cuda.get_device_name(device) or torch.cuda.get_device_capability(device) != (6, 1):
        raise RuntimeError("final требует целевую GPU GTX 1080 Ti")
    if config.seed not in (0, 1, 2):
        raise RuntimeError("final требует seed 0, 1 или 2")
    if config.eval_limit is not None or (eval_examples is not None and not eval_examples):
        raise RuntimeError("final требует полный непустой dev")


def load_model_and_tokenizer(config):
    # The fast tokenizer includes its vocabulary and merges in tokenizer.json.
    # Resolve the required files even if the cached snapshot is partial.
    tokenizer_files = ("config.json", "tokenizer_config.json", "tokenizer.json")
    snapshot = None
    for filename in tokenizer_files:
        cached_path = cached_file(config.model_name, filename, revision=config.model_revision)
        path = Path(cached_path) if cached_path else None
        if (
            path is None
            or path.name != filename
            or path.parent.parent.name != "snapshots"
            or path.parent.name != config.model_revision
            or (snapshot is not None and path.parent != snapshot)
            or not path.is_file()
        ):
            raise RuntimeError(f"Файл {filename} не найден в проверенном snapshot токенизатора")
        # The file may be a symlink to blobs/. The snapshot directory carries its revision.
        snapshot = path.parent
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name, revision=config.model_revision, dtype=torch.float32
    )
    return model, tokenizer, snapshot.name


def main() -> int:
    arguments = parse_arguments()
    config = apply_overrides(
        load_config(arguments.config),
        method=arguments.method,
        run_kind=arguments.run_kind,
        dataset=arguments.dataset,
        seed=arguments.seed,
        train_subset=arguments.train_subset,
        eval_limit=arguments.eval_limit,
    )
    if getattr(arguments, "epoch_selection", None):
        config = replace(config, epoch_selection=arguments.epoch_selection)
    epochs = getattr(arguments, "epochs", None)
    if epochs is not None and epochs <= 0:
        raise ValueError("--epochs требует положительное число")
    if epochs is not None:
        config = replace(config, train=replace(config.train, epochs=epochs))
    if config.epoch_selection and config.train.epochs != 3:
        raise ValueError("выбор эпохи требует --epochs 3")
    if not config.epoch_selection and config.run_kind == "final" and config.method != "none" and config.train.epochs != 2:
        raise ValueError("итоговый контроль требует две эпохи")
    run_id = new_run_id(config)
    run_directory = reserve_run_directory(arguments.output, config.run_kind, run_id)
    print(f"прогон: {run_id}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.run_kind == "final":
        require_clean_tracked_tree()
    if config.epoch_selection:
        validate_run(config, device)
    set_seed(config.seed)

    root = Path(config.data_root) / config.dataset
    layout = LAYOUTS[config.dataset]
    schemas = load_dataset_schemas(root, layout)

    train_examples, validation_examples = [], []
    indices = {"train": [], "validation": [], "eval": []}
    paths = [root / layout.eval_file, root / layout.tables_file]
    if config.method != "none":
        all_train = load_examples(root, layout, "train")
        train_indices, validation_indices = select_indices(
            len(all_train), config.train_subset, config.validation_size, config.subsample_seed
        )
        indices["train"], indices["validation"] = train_indices, validation_indices
        train_examples = [all_train[i] for i in train_indices]
        validation_examples = [all_train[i] for i in validation_indices]
        paths.append(root / layout.train_file)
        if config.epoch_selection:
            if not validation_examples:
                raise ValueError("выбор эпохи требует непустую валидацию")
            validation_db_ids = [example.db_id for example in validation_examples]
            validate_execution_data(
                [example.query for example in validation_examples], validation_db_ids, root, layout,
            )
            paths.extend(database_path(root, layout, db_id) for db_id in sorted(set(validation_db_ids)))
    def prepare_dev():
        eval_examples = load_examples(root, layout, "eval")
        validate_run(config, device, eval_examples)
        if config.eval_limit is not None:
            eval_examples = eval_examples[: config.eval_limit]
        indices["eval"] = list(range(len(eval_examples)))
        paths.extend(database_path(root, layout, db_id) for db_id in sorted({e.db_id for e in eval_examples}))

        gold = [example.query for example in eval_examples]
        db_ids = [example.db_id for example in eval_examples]
        execution_reason = None
        try:
            validate_execution_data(gold, db_ids, root, layout)
        except EvaluationDataError as error:
            if config.run_kind != "smoke":
                raise
            execution_reason = str(error)
        return eval_examples, gold, db_ids, execution_reason

    if not config.epoch_selection:
        eval_examples, gold, db_ids, execution_reason = prepare_dev()

    model, tokenizer, tokenizer_revision = load_model_and_tokenizer(config)
    model_revision = getattr(model.config, "_commit_hash", None)
    if model_revision != config.model_revision or tokenizer_revision != config.model_revision:
        raise RuntimeError("Ревизии модели и токенизатора не совпадают с конфигурацией")
    injection, report, truncated = adapt_and_train(
        config, model, tokenizer, train_examples, schemas, device, validation_examples
    )
    if config.epoch_selection:
        eval_examples, gold, db_ids, execution_reason = prepare_dev()
    provenance = collect_provenance(config, device, indices, paths, model_revision, tokenizer_revision)

    prompts = build_prompts(eval_examples, schemas, tokenizer)
    eval_truncated = count_truncated_prompts(
        tokenizer, prompts, max_length=config.max_length, max_new_tokens=config.max_new_tokens
    )
    if eval_truncated:
        print(f"внимание: на оценке усечено промптов: {eval_truncated} из {len(prompts)}")
    predicted = generate_sql(
        model, tokenizer, prompts,
        device=device, batch_size=config.eval_batch_size,
        max_new_tokens=config.max_new_tokens, max_length=config.max_length,
    )
    hardness = exact_match_by_hardness(gold, predicted, db_ids, root / layout.tables_file)
    metrics = {
        "exact_match": hardness["all"],
        "exact_match_by_hardness": hardness,
        "execution_accuracy": None,
        "execution_accuracy_reason": execution_reason,
        "truncated_prompts": truncated,
        "eval_truncated_prompts": eval_truncated,
        "evaluated": len(gold),
    }

    if "epoch_selection" in injection:
        metrics["epoch_selection"] = injection["epoch_selection"]

    if execution_reason is None:
        try:
            metrics["execution_accuracy"] = execution_accuracy(gold, predicted, db_ids, root, layout)
        except EvaluationDataError as error:
            if config.run_kind != "smoke":
                raise
            metrics["execution_accuracy_reason"] = str(error)


    write_predictions(run_directory / "predictions.jsonl", indices["eval"], db_ids, gold, predicted)
    artifacts = {"predictions": "predictions.jsonl"}
    if config.method != "none":
        save_adapter(model, config, run_directory / "adapter.pt")
        artifacts["adapter"] = "adapter.pt"
    card = build_result_card(config, injection, report, metrics, run_id=run_id,
                             provenance=provenance, artifacts=artifacts)
    path = write_result_card(card, run_directory)

    summary = (
        f"Exact Match {metrics['exact_match']:.4f}, "
        f"Execution Accuracy {metrics['execution_accuracy']}"
    )
    if report is not None:
        summary += (
            f", пик видеопамяти {report.peak_memory_bytes / 2**30:.2f} ГиБ, "
            f"время {report.seconds / 60:.1f} мин"
        )
    print(summary)
    print(f"карточка: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
