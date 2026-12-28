"""Fixed-cost left versus right identity padding. Reference checkpoint only, zero training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from source.rotloop_attention_test import reference,examples

SEED=4917063
def run(x,forward,mode):
    # 7 original tokens, then 6 new tokens plus a predicted carry per call.
    # Identical block boundaries in all arms. Token 0 is the group identity.
    n,L=x.shape
    pred=np.empty_like(x)
    for i in [0,*range(7,L,6)]:
        width=min(L-i,6 if i else 7)
        payload=x[:,i:i+width]
        if i:
            payload=np.column_stack((pred[:,i-1],payload))
        b=np.zeros((n,8),dtype=x.dtype)
        left=np.zeros(n,dtype=int)
        if mode=='left':
            left[:]=1
        elif mode=='conditional':
            left=((payload[:,0]==payload[:,1])&(payload[:,0]!=0)).astype(int)
        elif mode!='right':
            raise ValueError(mode)
        rr=np.arange(n)[:,None]
        b[rr,left[:,None]+np.arange(payload.shape[1])]=payload
        q=forward(b)
        pred[:,i:i+width]=q[rr,left[:,None]+int(i>0)+np.arange(width)]
    return pred

def batch(job):
    path,x,mode=job
    infer=reference(path)
    return run(x,lambda t:infer(t,'original'),mode)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('checkpoint',type=Path)
    ap.add_argument('--workers',type=int,default=2)
    a=ap.parse_args()
    x,y=examples(SEED,512,128)
    data={}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for mode in ['right','conditional','left']:
            p=np.concatenate(list(pool.map(batch,[(a.checkpoint,xx,mode) for xx in np.split(x,8)])))
            data[mode]=p.astype(np.uint8)
            print(mode,(p==y).all(1).sum(),(p[:,-1]==y[:,-1]).sum(),(p==y).mean(),flush=True)
    np.savez_compressed('data/padding_control.npz',**data)
