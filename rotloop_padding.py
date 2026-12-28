"""Optional replication. Run beside rotloop.py and ckpts/ using python rotloop_padding.py.
Same 512 sequences, all 20 models, right vs conditional vs always-left padding.
No training. The method uses the predicted carry only. Token zero is the identity.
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
SEED=4917063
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
    ap=argparse.ArgumentParser(description='RotLoop padding comparison on the 20 archived run IDs')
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
    x,y=examples(SEED,512,128)
    out=Path('padding_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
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
                tokens=torch.as_tensor(block,device=device,dtype=torch.long)
                return model(tokens,8).argmax(-1).cpu().numpy()
            predictions={}
            for mode in ['right','conditional','left']:
                p=np.concatenate([run(x[i:i+a.batch],forward,mode) for i in range(0,len(x),a.batch)])
                predictions[mode]=p.astype(np.uint8)
                base_ok=(predictions['right']==y).all(1)
                correct=(p==y).all(1)
                row=dict(run_id=rid,model=family,train_seed=seed,input_seed=SEED,
                         length=x.shape[1],samples=len(x),method=mode,calls=22,loops_per_call=8,
                         device=a.device,torch_version=str(torch.__version__),
                         gains_vs_right=int((correct&~base_ok).sum()),losses_vs_right=int((base_ok&~correct).sum()),
                         **score(p,y))
                if writer is None:
                    writer=csv.DictWriter(fp,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()
                print(f"[{idx:02}/20] {family} seed {seed} {mode} exact {row['exact_correct']}/512",flush=True)
            np.savez_compressed(out/(rid+'.npz'),**predictions)
            del model
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            z.write(path,path.name)
    print(f'Done in {time.perf_counter()-started:.1f}s. Share this file: {archive.resolve()}')

if __name__=='__main__':
    main()
