r"""Evaluate the 20 RotLoop checkpoints without training. Run next to the patched rotloop.py.
PowerShell: python .\rotloop_carry.py
Default uses CUDA only. Pass --device cpu to deliberately use CPU.
The 20 run IDs and model settings come from RotLoop_Final_Results.zip.
"""
import argparse
import csv
import itertools
import math
from datetime import datetime
from pathlib import Path
import time
import zipfile
import numpy as np

# Each list is ordered by training seed, starting at 1.
FAMILIES = {
    'rot_cap_pi8': 'cb8975a026 0c0c1723f3 85fe9b566f 77ad4a802b 88d76cd882 f714e3176a abc0b7f913',
    'diag': 'e8348ed598 bee9372182 84faba782f 9cf7984b99 9917d8d13c 514f7f97ba e578a461a7',
    'static_norot': '5fc382c2fa 845b0738d2 4a3717fd15',
    'static_rot': 'f9967a0ff6 0296e29176 3e745c931a',
}
RUNS = [(name,seed,run) for name,ids in FAMILIES.items()
        for seed,run in enumerate(ids.split(),1)]
# First three repeat the attention inputs. Last repeats the larger single-checkpoint check.
SETS = [(950031,256,32), (950032,128,64), (950033,32,128), (2365129,256,128)]

def examples(seed,n,length):
    pairs=list(itertools.combinations(range(5),2))
    group=[p for p in itertools.permutations(range(5))
           if sum(p[i]>p[j] for i,j in pairs)%2==0]
    ids={p:i for i,p in enumerate(group)}
    mul=np.array([[ids[tuple(p[j] for j in q)] for q in group] for p in group])
    x=np.random.default_rng(seed).integers(0,60,size=(n,length))
    y=x.copy()
    for i in range(1,length):
        y[:,i]=mul[y[:,i-1],x[:,i]]
    return x,y

def carry(x,forward,zeros):
    """Only x and the model enter this function. All retained prefixes are causal."""
    n,L=x.shape
    if L<8:
        raise ValueError('Minimum length is eight')
    pred=zeros((n,L))
    pred[:,:8]=forward(x[:,:8])
    for start in range(8,L,7):
        width=min(7,L-start)
        batch=zeros((n,8))
        batch[:,0]=pred[:,start-1]
        batch[:,1:1+width]=x[:,start:start+width]
        pred[:,start:start+width]=forward(batch)[:,1:1+width]
    return pred

def score(p,y):
    if p.shape!=y.shape or not np.all((p>=0)&(p<60)):
        raise ValueError("Unexpected prediction shape or class")
    ok=p==y
    last=ok[:,-1]
    exact=ok.all(1)
    return dict(last_correct=int(last.sum()),exact_correct=int(exact.sum()),
                last_accuracy=last.mean(),exact_accuracy=exact.mean(),
                all_position_accuracy=ok.mean(),final_correct_but_prefix_wrong=int((last&~exact).sum()),
                first8_exact=ok[:,:8].all(1).mean())

def main():
    ap=argparse.ArgumentParser(description='RotLoop carry evaluation on the 20 archived run IDs')
    ap.add_argument('--ckpts',type=Path,default=Path('ckpts'))
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--batch',type=int,default=128)
    ap.add_argument('--check',action='store_true',help='Check files and exit without inference')
    a=ap.parse_args()
    if a.batch<1:
        ap.error('Batch must be positive')
    paths={rid:a.ckpts/(rid+'.pt') for _,_,rid in RUNS}
    missing=[str(p) for p in paths.values() if not p.is_file()]
    if missing:
        ap.error('Missing expected checkpoints. Check the project directory or use --ckpts PATH.\n'+'\n'.join(missing))
    print('Found all 20 expected checkpoint files.',flush=True)
    if a.check:
        return
    import torch
    import rotloop as R
    if a.device=='cuda' and not torch.cuda.is_available():
        ap.error('CUDA unavailable. Activate the Python environment used for RotLoop or pass --device cpu.')
    device=torch.device(a.device)
    if device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
    if not hasattr(R.get_args([]),'theta_max'):
        ap.error('Use the bounded-angle version of rotloop.py that trained Arm B.')
    sets={seed:examples(seed,n,L) for seed,n,L in SETS}
    out=Path('carry_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    print('Saving to',out.resolve(),flush=True)
    started=time.perf_counter()
    with torch.inference_mode(), (out/'summary.csv').open('x',newline='',encoding='utf-8') as fp:
        writer=None
        for idx,(family,seed,rid) in enumerate(RUNS,1):
            cap=family=='rot_cap_pi8'
            cell='static_rot' if cap else family
            model=R.Looped(60,d=256,heads=4,layers=2,prelude=0,G=2,rank=8,
                           cell=R.CELLS[cell],omega_max=0.8 if cap else 4.0,
                           theta_max=0.392699081698724 if cap else 0.0)
            model.load_state_dict(torch.load(paths[rid],map_location='cpu',weights_only=True),strict=True)
            model=model.to(device).eval()
            def forward(block):
                return model(block,8).argmax(-1)
            def zeros(shape):
                return torch.zeros(shape,dtype=torch.long,device=device)
            predictions={}
            for inseed,(x,y) in sets.items():
                n,L=x.shape
                parts=[]
                for i in range(0,n,a.batch):
                    tokens=torch.as_tensor(x[i:i+a.batch],device=device,dtype=torch.long)
                    parts.append(carry(tokens,forward,zeros).cpu().numpy())
                p=np.concatenate(parts)
                predictions['pred'+str(inseed)]=p.astype(np.uint8)
                row=dict(run_id=rid,model=family,train_seed=seed,input_seed=inseed,
                         length=L,samples=n,method='carry',calls=1+math.ceil((L-8)/7),
                         loops_per_call=8,device=a.device,torch_version=str(torch.__version__),
                         **score(p,y))
                if writer is None:
                    writer=csv.DictWriter(fp,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()
            np.savez_compressed(out/(rid+'.npz'),**predictions)
            print(f"[{idx:02}/20] {family} seed {seed}  L128 n=256  final {row['last_accuracy']:.2%}  exact {row['exact_accuracy']:.2%}",flush=True)
            del model
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            z.write(path,path.name)
    print(f'Done in {time.perf_counter()-started:.1f}s. Share this file: {archive.resolve()}')

if __name__=='__main__':
    main()
