"""Audit all stored predictions. Run with Python 3.10+, NumPy and pandas, assertions enabled."""
import io,zipfile, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from rotloop_carry import SETS,RUNS
from padding_control import SEED
if not __debug__: raise RuntimeError("Omit -O so the checks can run.")
root=Path(__file__).parent
out=root/'outputs'
def sample(seed,n,L):
    # Directly compose arrays to check targets independently of the batch lookup generator.
    group=np.array([p for p in itertools.permutations(range(5)) if
        sum(p[i]>p[j] for i in range(5) for j in range(i+1,5))%2==0])
    x=np.random.default_rng(seed).integers(0,60,(n,L))
    p=np.tile(np.arange(5),(n,1))
    y=np.zeros_like(x)
    for j in range(L):
        p=np.take_along_axis(p,group[x[:,j]],axis=1)
        y[:,j]=(p[:,None,:]==group).all(2).argmax(1)
    return x,y

def event(x,y,stride):
    # Only for post-hoc attribution. At the first call, y[:,0] = x[:,0].
    # Subsequent comparisons use true prefix products, assuming no earlier error.
    return (x[:,1::stride]==y[:,:-1:stride]) & (y[:,:-1:stride]!=0)

def metrics(p,y):
    assert p.shape==y.shape and p.dtype.kind in 'iu' and p.min()>=0 and p.max()<60
    ok=p==y
    last=ok[:,-1]
    exact=ok.all(1)
    return dict(last_correct=last.sum(),exact_correct=exact.sum(),last_accuracy=last.mean(),
        exact_accuracy=exact.mean(),all_position_accuracy=ok.mean(),first8_exact=ok[:,:8].all(1).mean(),
        final_correct_but_prefix_wrong=(last&~exact).sum())

z=zipfile.ZipFile(root/'data/carry_sweep.zip')
assert z.testzip() is None
a=pd.read_csv(z.open('summary.csv'),float_precision='round_trip')
assert len(a)==80 and not a.duplicated(['input_seed','run_id']).any()
assert set(z.namelist())=={'summary.csv'}|{r+'.npz' for _,_,r in RUNS}
depth=pd.read_csv(out/'runs.csv')
assert set(zip(depth.model,depth.seed,depth.run_id))==set(RUNS)
trained=set(depth.loc[depth.L8>.95,'run_id'])
assert len(trained)==18
a['short_solved']=a.run_id.isin(trained)
with np.load(root/'data/carry_holdout.npz') as stored: previous=stored['pred']
shared=[]
byrun=[]
for s,n,L in SETS:
    x,y=sample(s,n,L)
    ev=event(x,y,7)
    hit=ev.any(1)
    first=ev.argmax(1)*7+1
    failed=[]
    b=a[a.input_seed==s]
    assert set(zip(b.model,b.train_seed,b.run_id))==set(RUNS)
    for row in b.itertuples():
        assert (row.length,row.samples,row.calls,row.loops_per_call,row.method)==(L,n,ev.shape[1],8,'carry')
        with np.load(io.BytesIO(z.read(row.run_id+'.npz')),allow_pickle=False) as f:
            p=f['pred'+str(s)]
        if s==2365129 and row.run_id=='3e745c931a':
            print("CPU vs CUDA unequal tokens",np.sum(previous!=p))
        scores=metrics(p,y)
        for k,v in scores.items(): assert abs(v-getattr(row,k))<1e-12,(row,k)
        if row.short_solved:
            failed.append((p!=y).any(1))
            firstwrong=(p!=y).argmax(1)
            same=hit & (p!=y).any(1) & (firstwrong==first)
            idx=np.where(same)[0]
            copy=(p[idx,first[idx]]==x[idx,first[idx]]).sum()
            byrun.append([s,row.run_id,hit.sum(),same.sum(),copy,((p!=y).any(1)&~hit).sum()])
    common=np.all(failed,axis=0)
    shared.append([s,L,n,ev.shape[1],hit.sum(),common.sum(),(hit&common).sum(),
                   (common & ~hit).sum(),(hit & ~common).sum(),(~hit).mean(),(1-59/3600)**ev.shape[1]])
shared=pd.DataFrame(shared,columns=['input_seed','length','samples','calls','flagged','shared_misses','overlap',
                 'shared_only','flag_only','observed_unflagged_fraction','expected_unflagged_fraction'])
shared.to_csv(out/'shared_misses.csv',index=False)
print(shared.to_string(index=False))
per=pd.DataFrame(byrun,columns=['input_seed','run_id','flagged','first_error_matches','copied_token','failed_without_flag'])
print(per.groupby('input_seed').sum(numeric_only=True))
per.to_csv(out/'first_error.csv',index=False)
a.to_csv(out/'carry_checked.csv',index=False)
g=a.groupby(['model','input_seed','length','samples'])
m=g.agg(seeds=('run_id','size'),last=('last_accuracy','mean'),exact=('exact_accuracy','mean'),
        positions=('all_position_accuracy','mean'),lowest_exact=('exact_accuracy','min'),highest_exact=('exact_accuracy','max'))
m.to_csv(out/'carry_groups.csv')
t=a[a.input_seed==2365129]
print('Training-length successes',t[t.short_solved][['last_accuracy','exact_accuracy']].agg(['mean','min','max']))
for q in [t,t[t.train_seed<=3],t[t.train_seed!=5]]:
    print(q.groupby('model')[['last_accuracy','exact_accuracy']].mean())
# Match prior attention scores only to the same evaluation inputs.
d=pd.concat([pd.read_csv(root/f'data/attention{L}.csv') for L in [32,64,128]])
d=d[d['mode'].isin(['original','combined'])]
joined=d.merge(a,on=['run_id','model','train_seed','length','input_seed','samples'],suffixes=('_attention','_carry'),validate='many_to_one')
assert len(joined)==120
joined.to_csv(out/'matched_carry_attention.csv',index=False)
x,y=sample(SEED,512,128)
flags=event(x,y,6).any(1)
res=[]
with np.load(root/'data/padding_control.npz') as f:
    exact={k:(f[k]==y).all(1) for k in f.files}
    for k in f.files:
        ok=exact[k]
        res.append(dict(mode=k,**metrics(f[k],y),flagged=flags.sum(),correct_on_flagged=(ok&flags).sum(),
                        gains_vs_right=(ok&~exact['right']).sum(),losses_vs_right=(~ok&exact['right']).sum()))
r=pd.DataFrame(res)
print(r.to_string(index=False))
r.to_csv(out/'padding_control.csv',index=False)
