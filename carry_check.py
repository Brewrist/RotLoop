"""Extra inference control for 3e745c931a only. Processes all prefixes, no true labels fed back."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from pathlib import Path
from source.rotloop_depth_probe import examples
import argparse

# Exact forward equations of source/rotloop_attention_test.py with eight loops.
# Causal right padding to 8 at the last step also allows the original reference function.
from source.rotloop_attention_test import reference
def carry(infer, x):
    n,L=x.shape
    assert L>=8
    products=infer(x[:,:8],"original")
    calls=1
    for i in range(8,L,7):
        chunk=x[:,i:i+7]
        block=np.zeros((n,8),dtype=x.dtype)
        block[:,0]=products[:,-1]
        block[:,1:1+chunk.shape[1]]=chunk
        predicted=infer(block,"original")
        products=np.column_stack((products,predicted[:,1:1+chunk.shape[1]]))
        calls+=1
    return products,calls

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    infer=reference(p.parse_args().checkpoint)
    arrays={}
    for seed,n,L in [(950031,256,32),(950032,128,64),(950033,32,128),(1620287,256,32)]:
        x,y=examples(seed,n,L)
        pred,calls=carry(infer,x)
        ok=pred==y
        print(seed,n,L,calls,ok[:,-1].sum(),ok.all(1).sum(),ok.mean(),flush=True)
        arrays['pred'+str(seed)]=pred
    np.savez_compressed('data/carry.npz',**arrays)
