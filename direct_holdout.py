"""Matched direct and combined checks on the 256 fresh carry inputs. CPU, seed 3 only."""
from carry_check import reference,examples,np,Path,argparse
from concurrent.futures import ProcessPoolExecutor

def batch(item):
    path,x,mode=item
    return reference(path)(x,mode)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('checkpoint',type=Path)
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    x,y=examples(2365129,256,128)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode in ('combined','original'):
            preds=list(pool.map(batch,[(args.checkpoint,q,mode) for q in np.split(x,16)]))
            pred=np.concatenate(preds)
            np.savez_compressed('data/'+mode+'_holdout.npz',pred=pred)
            ok=pred==y
            print(mode,ok[:,-1].sum(),ok.all(1).sum(),ok.mean(),flush=True)
