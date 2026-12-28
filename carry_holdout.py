"""Larger, fresh L=128 input check on the same uncapped checkpoint. CPU only."""
from carry_check import carry,reference,examples,np,Path,argparse
from concurrent.futures import ProcessPoolExecutor

def batch(item):
    path,x=item
    return carry(reference(path),x)[0]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('checkpoint',type=Path)
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    x,y=examples(2365129,256,128)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        preds=list(pool.map(batch,[(args.checkpoint,q) for q in np.split(x,8)]))
    pred=np.concatenate(preds)
    np.savez_compressed('data/carry_holdout.npz',pred=pred)
    ok=pred==y
    print('L=128, seed 2365129, n=256. Last, exact and mean position accuracy',ok[:,-1].sum(),ok.all(1).sum(),ok.mean())
