"""Export small, versionable result summaries from local run folders."""
import argparse
import json
from pathlib import Path
import csv
p = argparse.ArgumentParser()
p.add_argument('--runs', type=Path, default=Path('runs'))
p.add_argument('--output', type=Path, default=Path('experiments/results.csv'))
a = p.parse_args()
rows = []
for path in sorted(a.runs.glob('*/metrics.json')):
    metrics = json.loads(path.read_text())
    if metrics.get('status') != 'completed':
        continue
    metadata = json.loads((path.parent / 'run.json').read_text())
    args = metadata['args']
    rows.append(dict(run=path.parent.name, encoder=args.get('encoder', args.get('model')),
                     method=args.get('method', 'supervised'), seed=args['seed'],
                     subset=metrics.get('subset', False), validation_n=metrics['validation']['n'],
                     val_accuracy=metrics['validation']['accuracy'],
                     elapsed_seconds=metrics['elapsed_seconds'], device=metrics['device'],
                     git_commit=metadata['git_commit']))
if rows:
    with a.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(a.output)
else:
    print('No completed runs found.')
