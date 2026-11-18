# SPDX-License-Identifier: AGPL-3.0-only
"""Label-free TransCLIP-ZS on cached features. Upstream solver utilities: AGPL-3.0."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from experiment import metrics,save_submission
from tracking import start_run,write_json,sha256
from third_party.transclip.utils import Gaussian,init_mu,update_z,update_mu,update_sigma

@torch.inference_mode()
def affinity(x, device, block=256):
    n=len(x); gpu=x.to(device); cols=[]; values=[]
    for start in range(0,n,block):
        stop=min(start+block,n)
        sim=gpu[start:stop]@gpu.T
        sim[torch.arange(stop-start,device=device),torch.arange(start,stop,device=device)]=-torch.inf
        v,i=sim.topk(3,dim=1)
        cols.append(i.cpu().flatten());values.append(v.cpu().flatten())
    rows=torch.arange(n).repeat_interleave(3)
    return torch.sparse_coo_tensor(torch.stack([rows,torch.cat(cols)]),torch.cat(values),(n,n)).coalesce()

@torch.inference_mode()
def solve(x, prototypes, device):
    x=torch.as_tensor(x,dtype=torch.float32)
    y=torch.softmax(100*x@torch.as_tensor(prototypes,dtype=torch.float32),dim=1)
    z=y.clone();k=y.shape[1];d=x.shape[1]
    mu=init_mu(k,d,z,x,None,None)
    adapter=Gaussian(mu,torch.full((d,),1/d))
    w=affinity(x,device)
    for step in range(11):
        z=update_z(adapter(x,no_exp=True),y,z,w,1,3)
        if not torch.isfinite(z).all():raise ValueError('Nonfinite assignments')
        if step==10:break
        adapter=update_mu(adapter,0,x,z,None,None)
        adapter=update_sigma(adapter,0,x,z,None,None)
        adapter.std.clamp_(min=1e-8)
        print('iteration',step+1,flush=True)
    return z.numpy()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',type=Path,default=Path('runs/siglip2-so400m-zero-full'))
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,default=Path('runs/siglip2-so400m-transclip'))
    p.add_argument('--device',default='mps');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();torch.set_num_threads(4)
    source=json.loads((a.baseline/'run.json').read_text())
    cache={}
    for f in Path('.cache/features').glob('*.json'):
        s=json.loads(f.read_text())
        if s.get('clip_model')==source['args']['clip_model'] and s.get('limit')==0 and s.get('kind')=='clean':
            split=s['split']
            if split in ('validation','test') and s['data_sha256']==sha256(a.data/f'{split}.npz'):
                cache[split]=f.with_suffix('.npz')
    assert set(cache)=={'validation','test'}, 'Matching full feature caches required'
    start_run(a.output,a,[a.data/'validation.npz',a.data/'test.npz',a.baseline/'head.npz',*cache.values()])
    start=time.monotonic()
    with np.load(a.baseline/'head.npz') as h:proto=h['weights']
    result={'status':'completed','device':a.device,'subset':False,'method':'TransCLIP-ZS','temperature_scale':100,'neighbors':3,'iterations':10,'transductive':True,'cache_paths':{k:str(v) for k,v in cache.items()}}
    for split in ('validation','test'):
        with np.load(cache[split]) as f:x=f['features']
        with np.load(a.baseline/f'{split}_scores.npz') as f:
            ids=f['ids'];base=f['scores'];labels=f['labels'] if split=='validation' else None
        assert len(x)==len(ids) and np.allclose(x@proto,base,atol=1e-5), 'Cache/score alignment mismatch'
        print('Solving',split,len(x),flush=True)
        scores=solve(x,proto,a.device)
        if split=='validation':
            result['validation']=metrics(scores,labels)
            np.savez(a.output/'validation_scores.npz',scores=scores,labels=labels,ids=ids)
        else:
            np.savez(a.output/'test_scores.npz',scores=scores,ids=ids)
            save_submission(a.output/'submission.csv',ids,scores,a.data/'sample_submission.csv')
            result['test_changed_fraction']=float((scores.argmax(1)!=base.argmax(1)).mean())
    result['elapsed_seconds']=time.monotonic()-start
    write_json(a.output/'metrics.json',result)
    write_json(a.output/'encoder.json',{'baseline':str(a.baseline),'adaptation':'TransCLIP-ZS','feature_extraction_reused':True})
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
