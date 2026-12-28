"""RotLoop A5 inference experiments. No training, no writes to model files.

Reference (NumPy + SciPy, CPU, only the supplied static seed 3 checkpoint)
    python rotloop_attention_test.py ckpts/3e745c931a.pt --reference
    python rotloop_attention_test.py ckpts/3e745c931a.pt --reference --length 64 --samples 128 --seed 950032 --batch 16 --modes original,combined
PyTorch (place in your RotLoop folder)
    python rotloop_attention_test.py "ckpts/*.pt" --log results_armB_bounded.jsonl
The default 32-token test shares the same fresh examples across methods and
checkpoints. Use a different --seed for further validation. No chunking.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import glob
import hashlib
import itertools
import json
import os
import sys
import zipfile
if "--reference" in sys.argv:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

# (use recent window plus first token, cap first-token RoPE distance, freeze)
MODES = {"original": (False, False, False),
         "freeze": (False, False, True),
         "window_freeze": (True, False, True),
         "distance_freeze": (False, True, True),
         "window_distance": (True, True, False),
         "combined": (True, True, True)}


def examples(seed, n, length):
    pairs = list(itertools.combinations(range(5), 2))
    group = [p for p in itertools.permutations(range(5))
             if sum(p[i] > p[j] for i,j in pairs) % 2 == 0]
    idx = {p:i for i,p in enumerate(group)}
    mul = np.array([[idx[tuple(p[j] for j in q)] for q in group] for p in group])
    x = np.random.default_rng(seed).integers(0, 60, size=(n,length))
    y = x.copy()
    for i in range(1,length):
        y[:,i] = mul[y[:,i-1], x[:,i]]
    return x, y


def reference(path):
    """Read only known tensor buffers. No pickle execution."""
    from scipy.special import softmax, ndtr
    if hashlib.sha256(path.read_bytes()).hexdigest() != "39445099b9c4ae87bd7f4b59c39c0bd765757b1edb66c43961134b702eab773a":
        raise ValueError("Use --reference only for the original 3e745c931a.pt")
    with zipfile.ZipFile(path) as z:
        w = [np.frombuffer(z.read(f"3e745c931a/data/{i}"), "<f4" if i<19 else "<i8")
             for i in range(20)]
    for i in (0,3,4,5,6,9,10,11,12,13,15):
        w[i] = w[i].reshape(-1,1024 if i in (6,12) else 256)
    delta = np.logaddexp(0,w[17])[w[19]]
    decay = np.exp(-np.logaddexp(0,w[16])[w[19]] * delta)
    transition = decay * np.exp(1j * (w[18]*delta))

    def norm(x,i):
        return x * (1/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)) * w[i]

    def infer(x, mode):
        local, cap, freeze = MODES[mode]
        b, length = x.shape
        u = (w[0][x] @ w[13].T) * delta.repeat(2)
        h = np.zeros_like(u)
        angle = np.arange(length,dtype="f")[:,None]/(10000**(np.arange(0,64,2,dtype="f")/64))
        rot = np.exp(1j*angle)
        mask = np.triu(np.full((length,length),-np.inf,"f"),1)
        if local:
            mask += np.tril(np.full_like(mask,-np.inf),-7)
            mask[:,0] = 0
        for t in range(1,length+1):
            z = u + (h.view("complex64") * transition).view("f")
            for i in (1,7):
                qkv = (norm(z,i) @ w[i+2].T).reshape(b,length,3,4,64)
                raw,k,v = qkv.transpose(2,0,3,1,4)
                q = (raw.view("complex64")*rot).view("f")
                k = (k.view("complex64")*rot).view("f")
                scores = q @ k.swapaxes(-2,-1)
                if cap and length > 7:
                    # Only the score against key 0 changes. Other RoPE distances stay intact.
                    adj = (raw[:,:,7:].view("complex64")*rot[7]).view("f")
                    scores[:,:,7:,0] = (adj @ k[:,:,:1].swapaxes(-2,-1))[...,0]
                attn = softmax(scores/8 + mask,axis=-1) @ v
                z += attn.transpose(0,2,1,3).reshape(b,length,256) @ w[i+3].T
                a = norm(z,i+1) @ w[i+4].T
                z += (a*ndtr(a)) @ w[i+5].T
            # Position i (one-based) keeps its state after loop max(8, i+2).
            if freeze and t > 8:
                z[:,:t-3] = h[:,:t-3]
            h = z
        return (norm(h,14) @ w[15].T).argmax(-1)
    return infer


def pytorch_backend(path, row):
    import torch
    import torch.nn.functional as F
    import rotloop as R
    cfg = R.get_args([])
    vars(cfg).update(row["args"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model, _, _ = R.build(cfg, device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()

    @torch.inference_mode()
    def infer(x, mode):
        local, cap, freeze = MODES[mode]
        tokens = torch.as_tensor(x,device=device)
        e = model.embed(tokens)
        u = model.B(e)
        b,length,d = e.shape
        h = torch.zeros_like(e)
        pos = torch.arange(length,device=device)
        dist = pos[:,None]-pos[None,:]
        allowed = dist >= 0
        if local:
            allowed &= ((dist < 7) | (pos[None,:] == 0))
        for t in range(1,length+1):
            ah, scale = model.trans(h,e)
            z = ah + scale*u
            for layer in model.layers:
                heads = layer.h
                width = d//heads
                qkv = layer.qkv(layer.n1(z)).reshape(b,length,3,heads,width)
                raw,k,v = qkv.permute(2,0,3,1,4)
                q,k = R.rope(raw),R.rope(k)
                scores = q @ k.transpose(-2,-1)
                if cap and length > 7:
                    inv = 1/(10000**(torch.arange(0,width,2,device=device,dtype=torch.float32)/width))
                    c,s = torch.cos(7*inv),torch.sin(7*inv)
                    a,b2 = raw[:,:,7:,0::2],raw[:,:,7:,1::2]
                    adj = torch.stack((a*c-b2*s,a*s+b2*c),dim=-1).flatten(-2)
                    scores[:,:,7:,0] = (adj @ k[:,:,:1].transpose(-2,-1)).squeeze(-1)
                scores = (scores / (width**0.5)).masked_fill(~allowed, -torch.inf)
                attn = scores.softmax(-1) @ v
                z = z + layer.o(attn.transpose(1,2).reshape(b,length,d))
                z = z + layer.down(F.gelu(layer.up(layer.n2(z))))
            if freeze and t > 8:
                z[:,:t-3] = h[:,:t-3]
            h = z
        return model.head(model.norm(h)).argmax(-1).cpu().numpy()

    # Compare manual FP32 attention against the project's normal causal path.
    test,_ = examples(37, 8, 8)
    with torch.inference_mode():
        expected = model(torch.as_tensor(test,device=device),8).argmax(-1).cpu().numpy()
    if not np.array_equal(expected, infer(test,"original")):
        raise RuntimeError("FP32 baseline predictions differ on the 8-token check. Inspect before comparing.")
    return infer


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints",nargs="+")
    ap.add_argument("--log",default="results_armB_bounded.jsonl")
    ap.add_argument("--reference",action="store_true")
    ap.add_argument("--length",type=int,default=32,help="Tokens and recurrent steps (equal in this test)")
    ap.add_argument("--samples",type=int,default=256)
    ap.add_argument("--seed",type=int,default=950031,help="Evaluation data seed, independent of training")
    ap.add_argument("--batch",type=int,default=32)
    ap.add_argument("--modes",default=",".join(MODES))
    ap.add_argument("--out",type=Path,help="New directory only")
    args = ap.parse_args()
    if min(args.length,args.samples,args.batch) < 1:
        ap.error("Use positive length, samples and batch.")
    modes = args.modes.split(",")
    if not set(modes) <= set(MODES):
        ap.error("Choose from "+", ".join(MODES))
    paths = sorted({Path(p) for pattern in args.checkpoints for p in glob.glob(pattern)})
    if not paths:
        ap.error("No checkpoints found")
    if len(set(p.stem for p in paths)) != len(paths):
        ap.error("Use one checkpoint per run ID.")
    rows = {}
    if not args.reference:
        with open(args.log, encoding="utf-8-sig") as src:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                a = row["args"]
                if (a["group"]=="a5" and a["n"]==8 and a["T_train"]==8
                    and a["T_rand"]==0 and a["steps"]==120000 and not a.get("load")):
                    rows[row["run_id"]] = row
        for path in paths:
            if path.stem not in rows:
                print("Skipping unmatched or different training setup",path)
        paths = [p for p in paths if p.stem in rows]
        if not paths:
            ap.error("No matching A5 checkpoints with the original L=8, T=8 training setup")
    out = args.out or Path(datetime.now().strftime("attention_%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    print("Results directory",out,flush=True)
    x,y = examples(args.seed,args.samples,args.length)
    np.savez_compressed(out/"examples.npz",x=x,y=y)
    with (out/"summary.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["run_id","model","train_seed","backend","input_seed","length","loops",
                         "mode","samples","last_correct","exact_correct","last_accuracy",
                         "exact_accuracy","all_position_accuracy"])
        for path in paths:
            if args.reference:
                model,seed,backend="static_rot",3,"numpy"
                infer = reference(path)
            else:
                row=rows[path.stem]
                model,seed,backend=row.get("label") or row["cell"],row["seed"],"torch"
                infer = pytorch_backend(path,row)
            # On length and depth 8 none of the changes should affect the predictions.
            check=x[:8,:8]
            if not np.array_equal(infer(check,"original"),infer(check,"combined")):
                raise RuntimeError("An 8-token prediction changed in the invariance check")
            for mode in modes:
                pred=np.concatenate([infer(x[i:i+args.batch],mode) for i in range(0,len(x),args.batch)])
                ok=pred==y
                last=ok[:,-1]
                exact=ok.all(1)
                writer.writerow([path.stem,model,seed,backend,args.seed,args.length,args.length,
                                 mode,len(x),last.sum(),exact.sum(),last.mean(),exact.mean(),ok.mean()])
                f.flush()
                np.save(out/f"{path.stem}_{mode}.npy",pred.astype(np.uint8))
                print(f"{model} s{seed} {mode:18} last {last.mean():.2%}  exact {exact.mean():.2%}",flush=True)
    print("Saved",out/"summary.csv")


if __name__=="__main__":
    main()
