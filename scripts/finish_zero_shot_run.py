"""Validate a completed zero-shot submission and archive its small result files."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json, shutil
import numpy as np
import pandas as pd
from tracking import sha256, write_json
run=Path(sys.argv[1]); target=Path('experiments/records')/run.name
m=json.loads((run/'metrics.json').read_text())
a=json.loads((run/'run.json').read_text())['args']
s=pd.read_csv(run/'submission.csv');sample=pd.read_csv(Path(a['data'])/'sample_submission.csv')
assert m['status']=='completed' and s.columns.tolist()==['id','label']
assert len(s)==len(sample) and s.id.is_unique and np.array_equal(s.id,sample.id)
assert pd.api.types.is_integer_dtype(s.label) and s.label.between(0,9).all()
with np.load(run/'test_scores.npz') as scores:
    assert np.isfinite(scores['scores']).all()
    assert np.array_equal(pd.Series(scores['scores'].argmax(1),index=scores['ids']).loc[s.id].to_numpy(),s.label.to_numpy())
target.mkdir(parents=True,exist_ok=True)
for name in ('run.json','metrics.json','encoder.json'):
    shutil.copyfile(run/name,target/name)
write_json(target/'submission_verification.json',dict(rows=len(s),ids_match_sample=True,integer_labels_0_to_9=True,predictions_match_saved_scores=True,submission_sha256=sha256(run/'submission.csv'),kaggle_uploaded=False))
p=Path('experiments/README.md'); text=p.read_text(); heading=f'### Completed {run.name}'
if heading not in text:
    p.write_text(text+f'\n{heading}\n\nValidation accuracy: **{m["validation"]["accuracy"]:.2%}**. Runtime: {m["elapsed_seconds"]/60:.1f} minutes. Verified {len(s):,} predictions in `{run}/submission.csv`. Competition score pending; no target-domain improvement is claimed.\n')
print('Verified submission:',run/'submission.csv',flush=True)
