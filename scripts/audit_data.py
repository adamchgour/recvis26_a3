"""Inspect public archive structure, class balance and checksums, never infer test labels."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import numpy as np
import pandas as pd
from data import NpzImageDataset
from tracking import sha256, write_json
p = argparse.ArgumentParser()
p.add_argument('--data', type=Path, default=Path('data'))
p.add_argument('--output', type=Path, default=Path('experiments/data_audit.json'))
a = p.parse_args()
report = {}
for split in ['train', 'validation', 'test']:
    path = a.data / f'{split}.npz'
    with np.load(path) as archive:
        if split == 'test' and 'labels' in archive:
            raise ValueError('Test archive must be unlabeled')
    ds = NpzImageDataset(path, require_labels=split != 'test')
    report[split] = {'shape': list(ds.images.shape), 'dtype': str(ds.images.dtype),
                     'sha256': sha256(path), 'unique_ids': len(np.unique(ds.ids))}
    if ds.labels is not None:
        report[split]['class_counts'] = np.bincount(ds.labels, minlength=10).tolist()
    else:
        sample = pd.read_csv(a.data / 'sample_submission.csv')
        assert sample.columns.tolist() == ['id', 'label']
        assert np.array_equal(sample.id.to_numpy(), ds.ids)
        report[split]['sample_ids_aligned'] = True
write_json(a.output, report)
print(report)
