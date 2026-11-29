"""Сверка EA по сохранённым SQL без генерации и обучения."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from kanlora.data.loaders import LAYOUTS, database_path, load_examples
from kanlora.eval.execution import _outer_order_by, execute_query, results_match

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--data-root', type=Path, required=True)
args = parser.parse_args()
paths = sorted(args.source.glob('*/card.json'))
expected_cells = {(method, dataset) for method in ('none', 'lora', 'dora', 'kan_lora')
                  for dataset in ('spider', 'pauq')}
cells = [(p.parent.name.split('-')[0], p.parent.name.split('-')[1]) for p in paths]
if len(cells) != 8 or set(cells) != expected_cells:
    raise RuntimeError(f'Expected eight unique cells, found: {cells}')
args.output.mkdir(parents=True, exist_ok=True)
git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
summary = []
for path in paths:
    card = json.loads(path.read_text())
    dataset = path.parent.name.split('-')[1]
    layout = LAYOUTS[dataset]
    root = args.data_root / dataset
    examples = load_examples(root, layout, 'eval')
    predictions_path = path.with_name('predictions.jsonl')
    rows = [json.loads(line) for line in predictions_path.read_text().splitlines()]
    assert len(rows) == len(examples) == card['metrics']['evaluated']
    assert [(row['index'], row['db_id'], row['gold_sql']) for row in rows] == [
        (i, example.db_id, example.query) for i, example in enumerate(examples)
    ]
    metrics = card['metrics']
    old_count = new_count = 0
    changed = []
    for row in rows:
        gold = row['gold_sql']
        database = database_path(root, layout, row['db_id'])
        a = execute_query(database, gold)
        b = execute_query(database, row['predicted_sql'])
        if a.failed or b.data_error:
            raise RuntimeError(f"Data error: {row['db_id']} index {row['index']}")
        # Протокол до исправления #15: src/kanlora/eval/execution.py в 7c35cad.
        old = False if b.failed else (
            a.rows == b.rows if 'order by' in gold.lower()
            else sorted(map(repr, a.rows)) == sorted(map(repr, b.rows))
        )
        new = results_match(a, b, _outer_order_by(gold))
        old_count += old
        new_count += new
        if old != new:
            changed.append({'index': row['index'], 'db_id': row['db_id'], 'old': old, 'new': new})
    old_ea = old_count / len(rows)
    if old_ea != metrics['execution_accuracy']:
        raise RuntimeError(f'Old EA mismatch for {path}: {old_ea} != {metrics["execution_accuracy"]}')
    result = {
        'git_commit': git_commit, 'source_card': str(path), 'source_predictions': str(predictions_path),
        'predictions_sha256': hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        'execution_sha256': hashlib.sha256(Path('src/kanlora/eval/execution.py').read_bytes()).hexdigest(),
        'evaluated': len(rows), 'old_execution_accuracy': old_ea,
        'execution_accuracy': new_count / len(rows), 'changed': changed,
        'exact_match': metrics['exact_match'], 'exact_match_by_hardness': metrics['exact_match_by_hardness'],
    }
    target = args.output / path.parent.name
    target.mkdir(exist_ok=True)
    (target / 'card.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    summary.append({'cell': path.parent.name, 'old': old_ea, 'new': result['execution_accuracy'], 'changed': len(changed)})
    print(summary[-1], flush=True)
(args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
