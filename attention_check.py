"""Independent checkpoint input check. NumPy inference only, no training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from source import rotloop_attention_test as a
import numpy as np
import argparse,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
a.MODES.update(window=(True,False,False), distance=(False,True,False))
seed=1620287
def score(inputs):
    path,mode=inputs
    x,y=a.examples(seed,256,32)
    model=a.reference(path)
    pred=np.concatenate([model(x[i:i+32],mode) for i in range(0,256,32)])
    print(mode, int((pred[:,-1]==y[:,-1]).sum()),flush=True)
    return pred
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    x,y=a.examples(seed,256,32)
    with ProcessPoolExecutor(max_workers=args.workers) as e:
        preds=dict(zip(a.MODES,e.map(score,[(args.checkpoint,m) for m in a.MODES])))
    np.savez_compressed('data/attention_fresh.npz', x=x, y=y, **preds)
