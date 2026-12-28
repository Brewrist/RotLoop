"""Rebuild the RotLoop report tables from frozen results. Run with assertions enabled."""
import io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from source.rotloop_depth_probe import examples
from source.rotloop_attention_test import MODES
if not __debug__:
    raise RuntimeError("Run without -O for data validation")
base=Path(__file__).resolve().parent
raw=base/'data'
out=base/'outputs'
out.mkdir(exist_ok=True)
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False)
    return df
z=zipfile.ZipFile(raw/'RotLoop_Final_Results.zip')
assert z.testzip() is None
names={k.replace('\\','/'):k for k in z.namelist()}
def read(name):
    return io.BytesIO(z.read(names['full_depth_probe/'+name]))
log=[json.loads(row) for row in z.read('results_armB_bounded.jsonl').splitlines()]
summary=pd.read_csv(read('summary.csv'),float_precision='round_trip').set_index('run_id')
assert len(log)==len(summary)==len({r['run_id'] for r in log})==20
depths=[8,16,32,48,64,96,128]
x,y=examples(817203,1024,32)
def product(x):
    # Independent check by composing the actual permutation arrays, in order.
    from itertools import permutations
    perms=np.array([p for p in permutations(range(5)) if sum(p[i]>p[j] for i in range(5) for j in range(i+1,5))%2==0])
    p=perms[x[:,0]]
    for col in x[:,1:].T:
        p=np.take_along_axis(p,perms[col],axis=1)
    return (p[:,None,:]==perms).all(2).argmax(1)
true_blocks=product(x.reshape(-1,8)).reshape(-1,4)
assert np.array_equal(product(true_blocks),y[:,-1])
rows=[]
for r in log:
    run=r['run_id']
    s=summary.loc[run]
    label=r.get('label') or r['cell']
    seed=r['seed']
    a=r['args']
    assert a['group']=='a5' and a['n']==a['T_train']==8 and a['T_rand']==0 and a['steps']==120000
    assert s.model.split()==[label,'/','Seed',str(seed)] and s.input_seed==817203 and s.samples==1024
    assert s.engine=='PyTorch FP32' and r['curve'][-1][0]==119999
    if label=='rot_cap_pi8':
        assert np.isclose(a['theta_max'],np.pi/8) and a['omega_max']==0.8
        assert r['diag']['transition']['effective_angle_max_abs_deg'] <= 22.50001
    d=pd.read_csv(read(run+'.csv'),float_precision='round_trip').pivot(index='loop',columns='prefix_length',values='last_accuracy')
    assert list(d.index)==list(d.columns)==list(range(1,33))
    assert d.notna().all().all() and ((d>=0)&(d<=1)&((1024*d)%1==0)).all().all()
    for L,T in [(8,8),(16,16),(24,24),(32,16),(32,32)]:
        assert d.loc[T,L]==s[f'L{L}_T{T}']
    with np.load(read(run+'_composition.npz'),allow_pickle=False) as f:
        assert np.array_equal(f['x'],x) and np.array_equal(f['target'],y[:,-1])
        local=f['predicted_blocks']
        pred=f['prediction']
        assert local.shape==(1024,4) and pred.shape==(1024,)
        final=pred==y[:,-1]
        assert final.mean()==s.L32_four_blocks_T8_then_T8
        allgood=(local==true_blocks).all(1)
        rows.append(dict(run_id=run,model=label,seed=seed,hours=r['train_s']/3600,
            first_loss_below_1=next((c[0] for c in r['curve'] if c[1]<1),None),
            **{f'T{t}':r['eval'][f'T{t}_len8']['last'] for t in depths},
            **{f'all_T{t}':r['eval'][f'T{t}_len8']['all'] for t in depths},
            **{f'L{l}':s[f'L{l}_T{l}'] for l in [8,16,24,32]},
            L32_T16=s.L32_T16,L32_best=d[32].max(),L32_best_T=d[32].idxmax(),
            composed=final.mean(),block_accuracy=(local==true_blocks).mean(),
            exact_four=allgood.mean(),wrong_block_and_wrong_final=int((~allgood & ~final).sum()),
            right_blocks_wrong_final=int((allgood & ~final).sum()),
            second_pass_vs_predicted_product=(product(local)==pred).mean()))
runs=save(pd.DataFrame(rows).sort_values(['model','seed']),'runs')
assert runs.groupby('model').seed.apply(list).to_dict()=={'diag':list(range(1,8)),'rot_cap_pi8':list(range(1,8)),
                                                         'static_norot':[1,2,3],'static_rot':[1,2,3]}
assert runs.loc[runs.model.eq('rot_cap_pi8') & runs.seed.le(3),'first_loss_below_1'].max()<=60000
# 200 unique checkpoint/length/mode records. Average within training family, keeping every seed.
att=pd.concat([pd.read_csv(raw/f'attention{L}.csv',float_precision='round_trip') for L in (32,64,128)],ignore_index=True)
assert len(att)==200 and not att.duplicated(['run_id','length','mode']).any()
for L,n,seed in [(32,256,950031),(64,128,950032),(128,32,950033)]:
    b=att[att.length==L]
    assert (b.samples.eq(n)&b.input_seed.eq(seed)&b.loops.eq(L)&b.backend.eq('torch')).all()
    modes=set(MODES) if L==32 else {'original','combined'}
    for r in runs.itertuples():
        t=b[b.run_id==r.run_id]
        assert set(t['mode'])==modes and t.model.eq(r.model).all() and t.train_seed.eq(r.seed).all()
for k in ('last','exact'):
    assert np.array_equal(att[k+'_correct']/att.samples,att[k+'_accuracy'])
assert (att.exact_correct<=att.last_correct).all()
assert (att.exact_accuracy<=att.all_position_accuracy).all() and att.all_position_accuracy.le(1).all()
pilot=pd.read_csv(raw/'rotloop_attention_results.csv')
cross=att.merge(pilot,on=['run_id','length','mode','input_seed'],suffixes=('','_prior'))
assert len(cross)==10 and cross.last_correct.eq(cross.last_correct_prior).all() and cross.exact_correct.eq(cross.exact_correct_prior).all()
assert np.max(abs(cross.all_position_accuracy-cross.all_position_accuracy_prior)*cross.length*cross.samples)<=1
means=save(att.groupby(['model','length','mode']).agg(seeds=('train_seed','size'),n_per_seed=('samples','first'),
    last=('last_accuracy','mean'),median=('last_accuracy','median'),worst=('last_accuracy','min'),best=('last_accuracy','max'),
    exact=('exact_accuracy','mean'),positions=('all_position_accuracy','mean')).reset_index(),'attention_means')
allcols=[f'T{t}' for t in depths]+['L8','L16','L24','L32','composed','block_accuracy','exact_four']
depth=save(runs.groupby('model')[allcols].mean().reset_index(),'depth_means')
merged=runs[['run_id','model','seed','T32','T128','L32','composed']].copy()
for L in (32,64,128):
    for mode in ('original','combined'):
        t=att[(att.length==L)&(att['mode']==mode)].set_index('run_id')
        for m in ('last','exact'):
            merged[f'{mode}_{L}_{m}']=merged.run_id.map(t[m+'_accuracy'])
save(merged,'by_seed')
pairs=[]
for metric in ['T32','T128','combined_32_last','combined_32_exact','combined_64_last','combined_128_last','composed']:
    a=merged.pivot(index='seed',columns='model',values=metric)
    for group,z0 in [('screen',a.iloc[:3]),('follow_up',a.iloc[3:]),('all',a)]:
        delta=z0.rot_cap_pi8-z0['diag']
        pairs.append(dict(metric=metric,cohort=group,capped=z0.rot_cap_pi8.mean(),diagonal=z0['diag'].mean(),
            mean_difference=delta.mean(),median_difference=delta.median(),wins=(delta>0).sum(),
            losses=(delta<0).sum(),ties=(delta==0).sum()))
save(pd.DataFrame(pairs),'paired')
extra=[]
with np.load(raw/'attention_fresh.npz') as f:
    a,b=examples(1620287,256,32)
    assert np.array_equal(a,f['x']) and np.array_equal(b,f['y'])
    assert len(f.files)==10
    for k in f.files:
        if k not in ['x','y']:
            ok=f[k]==b
            extra.append([1620287,k,32,256,ok[:,-1].sum(),ok.all(1).sum(),ok.mean()])
with np.load(raw/'carry.npz') as f:
    for seed,n,L in [(950031,256,32),(950032,128,64),(950033,32,128),(1620287,256,32)]:
        _,b=examples(seed,n,L)
        ok=f['pred'+str(seed)]==b
        extra.append([seed,'carry',L,n,ok[:,-1].sum(),ok.all(1).sum(),ok.mean()])
save(pd.DataFrame(extra,columns=['seed_input','mode','length','samples','last_correct','exact_correct','all_position_accuracy']),'extra_controls')
print('Checked 20 run logs, 20 x 1024 depth cells, 20 composition files and 200 attention records.')
print('Recorded training hours',runs.hours.sum())
print(depth.round(5).to_string(index=False))
print(pd.DataFrame(pairs).round(5).to_string(index=False))
ablate=att[att.length==32].pivot(index=['run_id','model','train_seed'],columns='mode',values=['last_accuracy','exact_accuracy'])
contrasts=[]
for metric in ('last_accuracy','exact_accuracy'):
    for ref in ('original','window_distance','window_freeze','distance_freeze'):
        delta=ablate[metric]['combined']-ablate[metric][ref]
        for model in ('all',*sorted(runs.model.unique())):
            z0=delta if model=='all' else delta.xs(model,level='model')
            contrasts.append([model,metric,ref,len(z0),z0.mean(),z0.median(),(z0>0).sum(),(z0==0).sum(),(z0<0).sum()])
save(pd.DataFrame(contrasts,columns=['model','metric','reference','seeds','combined_minus_reference','median_diff','wins','ties','losses']),'attention_contrasts')
_,truth=examples(2365129,256,128)
hold=[]
for k in ('original','combined','carry'):
    with np.load(raw/(k+'_holdout.npz')) as file:
        pred=file['pred']
        assert pred.shape==truth.shape
        ok=pred==truth
        hold.append([k,ok[:,-1].sum(),ok.all(1).sum(),ok.mean(),(ok[:,-1]&~ok.all(1)).sum()])
print(save(pd.DataFrame(hold,columns=['mode','last_of_256','exact_of_256','all_positions','right_final_inexact_prefix']),'fresh128'))
