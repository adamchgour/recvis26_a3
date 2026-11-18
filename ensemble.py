"""Fixed equal-weight ensemble; per-model scales estimated on validation without labels."""
import argparse,time
from pathlib import Path
import numpy as np
from experiment import metrics,save_submission
from tracking import start_run,write_json


def read_scores(path):
    with np.load(path) as a:
        ids=a['ids'];scores=a['scores'].astype(np.float64)
        labels=a['labels'] if 'labels' in a else None
    if scores.shape!=(len(ids),10) or len(np.unique(ids))!=len(ids) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid score archive: {path}')
    return ids,scores,labels


def align(reference,ids,scores,labels=None):
    if set(reference)!=set(ids):raise ValueError('Model IDs differ')
    lookup={v:i for i,v in enumerate(ids)}
    order=np.array([lookup[v] for v in reference])
    return scores[order],None if labels is None else labels[order]


def centered(scores):
    return scores-scores.mean(axis=1,keepdims=True)


def scale_from_validation(scores):
    scale=float(np.sqrt(np.mean(centered(scores)**2)))
    if scale<1e-12:raise ValueError('Degenerate score scale')
    return scale


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pe',type=Path,required=True)
    p.add_argument('--siglip',type=Path,default=Path('runs/siglip2-so400m-zero-full'))
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,default=Path('runs/pe-siglip-ensemble'))
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    paths=[r/f'{s}_scores.npz' for r in (a.pe,a.siglip) for s in ('validation','test')]
    for path in paths:
        if not path.is_file():raise FileNotFoundError(f'Missing {path}; transfer saved scores, no re-extraction needed.')
    start_run(a.output,a,paths+[a.data/'sample_submission.csv'])
    start=time.monotonic()
    vi,pv,y=read_scores(a.pe/'validation_scores.npz')
    si,sv,sy=read_scores(a.siglip/'validation_scores.npz');sv,sy=align(vi,si,sv,sy)
    if y is None or sy is None or not np.array_equal(y,sy):raise ValueError('Validation labels differ')
    scales=[scale_from_validation(v) for v in (pv,sv)]
    result={'status':'completed','method':'equal-weight score ensemble','device':'cpu','subset':False,
            'scales':scales,'weights':[0.5,0.5],
            'normalization':'Subtract each image class-score mean; divide by model RMS of centered validation scores. No labels used to estimate scales.'}
    val=.5*centered(pv)/scales[0]+.5*centered(sv)/scales[1]
    result['validation']=metrics(val,y)
    result['individual_validation']={'pe':metrics(pv,y),'siglip':metrics(sv,y)}
    np.savez(a.output/'validation_scores.npz',ids=vi,labels=y,scores=val)
    ids,pt,_=read_scores(a.pe/'test_scores.npz')
    si,st,_=read_scores(a.siglip/'test_scores.npz');st,_=align(ids,si,st)
    scores=.5*centered(pt)/scales[0]+.5*centered(st)/scales[1]
    result['test_disagreement']=float((pt.argmax(1)!=st.argmax(1)).mean())
    result['test_changed_from_pe']=float((scores.argmax(1)!=pt.argmax(1)).mean())
    np.savez(a.output/'test_scores.npz',ids=ids,scores=scores)
    save_submission(a.output/'submission.csv',ids,scores,a.data/'sample_submission.csv')
    result['elapsed_seconds']=time.monotonic()-start
    write_json(a.output/'metrics.json',result)
    write_json(a.output/'encoder.json',{'members':[str(a.pe),str(a.siglip)],'weights':[.5,.5]})
    print('Validation:',result['validation']['accuracy'],'Submission:',a.output/'submission.csv')
if __name__=='__main__':main()
