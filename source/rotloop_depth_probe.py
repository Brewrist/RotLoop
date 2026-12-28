"""Measure A5 running-product accuracy by loop and token, without training.

Run from the project folder with Python 3.10+ and numpy installed.
  python rotloop_depth_probe.py 3e745c931a.pt --reference
  python rotloop_depth_probe.py ckpts/*.pt --log results_armB_bounded.jsonl

Default: use your rotloop.py and PyTorch, with the training flags from the log.
The checkpoint filename stem must equal its run_id. Unmatched files are skipped.
Reference: use a NumPy/SciPy FP32 forward pass for the one supplied checkpoint.
Matplotlib is optional. The CSV always contains every position at every loop.
The 32-token composition test uses four independent 8-token predictions as
the input for a second pass. Only predicted tokens cross between passes.
Each invocation creates a new output directory. No checkpoint is updated.
"""
import argparse
import csv
import glob
import hashlib
import itertools
import json
from pathlib import Path
import zipfile
import os
import sys
if "--reference" in sys.argv:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


def examples(seed, count, length):
    # Same lexicographic even permutations and composition order as rotloop.py.
    pairs = list(itertools.combinations(range(5), 2))
    group = [p for p in itertools.permutations(range(5))
             if sum(p[i] > p[j] for i, j in pairs) % 2 == 0]
    index = {p: i for i, p in enumerate(group)}
    mul = np.array([[index[tuple(p[k] for k in q)] for q in group] for p in group])
    x = np.random.default_rng(seed).integers(0, len(group), size=(count, length))
    y = x.copy()
    for j in range(1, length):
        y[:, j] = mul[y[:, j-1], x[:, j]]
    return x, y


def torch_scores(path, row, x, y, args, predict=False):
    outputs = []
    import torch
    import rotloop as R
    cfg = R.get_args([])
    vars(cfg).update(row["args"])
    if cfg.group != "a5":
        raise ValueError("This probe requires A5.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = R.build(cfg, device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    # This follows Looped.forward in FP32 and reads out every loop in one pass.
    # No sequence-mean router ablation, which could give future information.
    hits = torch.zeros((args.loops, x.shape[1]), device=device, dtype=torch.long)
    with torch.inference_mode():
        for i in range(0, len(x), args.batch):
            e = model.embed(torch.as_tensor(x[i:i+args.batch], device=device))
            if not predict:
                target = torch.as_tensor(y[i:i+args.batch], device=device)
            u = model.B(e)
            h = torch.zeros_like(e)
            for t in range(args.loops):
                ah, sc = model.trans(h, e)
                h = model.core(ah + sc * u)
                if not predict:
                    prediction = model.head(model.norm(h)).argmax(-1)
                    hits[t] += (prediction == target).sum(0)
            if predict:
                prediction = model.head(model.norm(h)).argmax(-1)
                outputs.append(prediction[:, -1].cpu().numpy())
    if predict:
        return np.concatenate(outputs)
    return hits.cpu().numpy() / len(x)


def reference_scores(path, row, x, y, args, predict=False):
    # Use the known storage layout only on the exact file that was inspected.
    # No pickle deserialization. Other checkpoints use the PyTorch path above.
    outputs = []
    from scipy.special import ndtr, softmax
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "39445099b9c4ae87bd7f4b59c39c0bd765757b1edb66c43961134b702eab773a":
        raise ValueError("Reference mode is only for the supplied 3e745c931a.pt.")
    with zipfile.ZipFile(path) as z:
        w = [np.frombuffer(z.read(f"3e745c931a/data/{i}"), "<f4" if i < 19 else "<i8")
             for i in range(20)]
    # Storage order: embedding, two blocks of six tensors, injection, norm,
    # classifier, gamma, delta, omega and group index.
    for k in (0, 3, 4, 5, 6, 9, 10, 11, 12, 13, 15):
        w[k] = w[k].reshape(-1, 1024 if k in (6, 12) else 256)
    delta = np.logaddexp(0, w[17])[w[19]]
    decay = np.exp(-np.logaddexp(0, w[16])[w[19]] * delta)
    transition = decay * np.exp(1j * (w[18] * delta))
    length = x.shape[1]
    angles = np.arange(length, dtype="f")[:, None] / (10000 ** (np.arange(0, 64, 2, dtype="f") / 64))
    rope = np.exp(1j * angles)
    mask = np.triu(np.full((length, length), -np.inf, "f"), 1)

    def norm(z, k):
        return z * (1 / np.sqrt((z*z).mean(-1, keepdims=True) + 1e-6)) * w[k]

    hits = np.zeros((args.loops, length), dtype=np.int64)
    for j in range(0, len(x), args.batch):
        u = (w[0][x[j:j+args.batch]] @ w[13].T) * delta.repeat(2)
        h = np.zeros_like(u)
        b = len(u)
        for t in range(args.loops):
            h = u + (h.view("complex64") * transition).view("f")
            for k in (1, 7):
                qkv = (norm(h, k) @ w[k+2].T).reshape(b, length, 3, 4, 64)
                q, key, value = qkv.transpose(2, 0, 3, 1, 4)
                q = (q.view("complex64") * rope).view("f")
                key = (key.view("complex64") * rope).view("f")
                a = softmax((q @ key.swapaxes(-2, -1)) / 8 + mask, axis=-1) @ value
                h += a.transpose(0, 2, 1, 3).reshape(b, length, 256) @ w[k+3].T
                a = norm(h, k+1) @ w[k+4].T
                h += (a * ndtr(a)) @ w[k+5].T
            if not predict:
                pred = (norm(h, 14) @ w[15].T).argmax(-1)
                hits[t] += (pred == y[j:j+b]).sum(0)
        if predict:
            pred = (norm(h, 14) @ w[15].T).argmax(-1)
            outputs.append(pred[:, -1])
        elif (j // args.batch) % 8 == 0 or j+b == len(x):
            print(f"Scored {j+b}/{len(x)}", flush=True)
    if predict:
        return np.concatenate(outputs)
    return hits / len(x)


def save_chart(scores, stem, title, count, engine, train_n, train_t):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.ticker import PercentFormatter
    except ImportError:
        print("Install matplotlib to also generate the plot.")
        return
    t, n = scores.shape
    ink, muted = "#112c40", "#405e70"
    palette = LinearSegmentedColormap.from_list("accuracy",
                ["#f2f4f6", "#b4dfdc", "#48b4af", "#17747f", "#073452"])
    fig = plt.figure(figsize=(11.8, 6.8), facecolor="white")
    fig.text(.073, .925, "How many loops does each prefix need?", weight="bold",
             size=22, color=ink)
    fig.text(.074, .868, f"{title}   /   A5   /   {count:,} fresh sequences   /   {engine}",
             size=12, color=muted)
    ax = fig.add_axes([.075, .22, .385, .56])
    img = ax.imshow(scores, origin="lower", extent=(.5,n+.5,.5,t+.5),
                    aspect="auto", interpolation="nearest", cmap=palette, vmin=0, vmax=1)
    ax.set_title("Accuracy at each position", loc="left", fontsize=14, fontweight="bold", pad=13, color=ink)
    if train_n <= n and train_t <= t:
        ax.scatter([train_n], [train_t], s=70, edgecolor="white", color="#de623b", zorder=4)
        ax.annotate("Training limit", (train_n, train_t), xytext=(13, -16), textcoords="offset points",
                    fontsize=10, weight="bold", color="#98371e", bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_ylabel("Loops completed", fontsize=11, color=ink)
    ax.set_xlabel("Prefix length in tokens", fontsize=11, color=ink)
    def ticks(limit):
        return [1] + list(range(4, limit+1, 4))
    ax.set_xticks(ticks(n))
    ax.set_yticks(ticks(t))
    cb = fig.colorbar(img, cax=fig.add_axes([.075, .089, .385, .023]), orientation="horizontal",
                      ticks=[0,.25,.5,.75,1], format=PercentFormatter(1,decimals=0))
    cb.ax.tick_params(length=0, pad=5, colors=muted)
    cb.outline.set_visible(False)
    right = fig.add_axes([.56, .22, .39, .56])
    right.set_title("Last-token accuracy by prefix length", loc="left",
                    fontsize=14, fontweight="bold", pad=13, color=ink)
    for length, color in zip([8, 16, 24, 32], ["#164875","#cb4a21","#018676","#8265a9"]):
        if length > n:
            continue
        right.plot(np.arange(1,t+1), scores[:,length-1], color=color, lw=2.4,
                   label=f"{length} tokens")
        if length <= t:
            right.scatter([length], [scores[length-1,length-1]], s=54, c=color, edgecolor="white", zorder=4)
    right.set_xlim(.5,t+.5)
    right.set_ylim(-.02,1.035)
    right.set_xticks(ticks(t))
    right.set_yticks(np.linspace(0,1,6))
    right.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    right.set_xlabel("Loops completed", fontsize=11, color=ink)
    right.grid(axis="y", color="#dae4ea")
    right.legend(loc="upper center", bbox_to_anchor=(.5,-.185), ncol=2,
                 fontsize=10, frameon=False, labelcolor=ink)
    for axis in (ax, right):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, colors=muted)
    fig.savefig(stem.with_suffix(".png"), dpi=170)
    plt.close(fig)


def compose(score_fn, path, row, x, args):
    # A5 is associative. The indices used as output classes are also valid inputs.
    # No labels or multiplication table are provided to either stage.
    cfg = argparse.Namespace(**vars(args))
    cfg.loops = 8

    def predict(tokens):
        return score_fn(path, row, tokens, None, cfg, predict=True)

    local = predict(x.reshape(-1, 8)).reshape(len(x), 4)
    return local, predict(local)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="One or more .pt files or wildcard patterns")
    parser.add_argument("--log", default="results_armB_bounded.jsonl")
    parser.add_argument("--reference", action="store_true", help="Use NumPy for 3e745c931a.pt only")
    parser.add_argument("--seed", type=int, default=817203, help="Seed for fresh evaluation sequences")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--loops", type=int, default=32)
    parser.add_argument("--out", type=Path, help="New output folder")
    args = parser.parse_args()
    if min(args.samples, args.batch, args.loops) < 1:
        parser.error("samples, batch and loops must be positive")
    paths = sorted({Path(p) for pat in args.checkpoints for p in glob.glob(pat)})
    if not paths:
        parser.error("No checkpoints found. Check the path or wildcard.")
    rows = {}
    if not args.reference:
        with open(args.log, encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    rows[row["run_id"]] = row
        for path in paths:
            if path.stem not in rows or rows[path.stem]["group"] != "a5":
                print("Skipping unmatched or non-A5 checkpoint", path)
        paths = [p for p in paths if p.stem in rows and rows[p.stem]["group"] == "a5"]
        if not paths:
            parser.error("No matching A5 run IDs in the log.")
    if len({p.stem for p in paths}) != len(paths):
        parser.error("Please pass only one checkpoint per run ID.")
    if args.out is None:
        from datetime import datetime
        args.out = Path(datetime.now().strftime("depth_probe_%Y%m%d_%H%M%S_%f"))
    args.out.mkdir(parents=True, exist_ok=False)
    x, y = examples(args.seed, args.samples, 32)
    engine = "NumPy FP32" if args.reference else "PyTorch FP32"
    fn = reference_scores if args.reference else torch_scores
    with (args.out / "summary.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", "model", "engine", "input_seed", "samples",
                         "L8_T8", "L16_T16", "L24_T24", "L32_T16", "L32_T32",
                         "L32_four_blocks_T8_then_T8"])
        for path in paths:
            row = rows.get(path.stem)
            if args.reference:
                title, n, t = "Static rotation (uncapped)   /   Seed 3", 8, 8
            else:
                title = f"{row.get('label') or row['cell']}   /   Seed {row['seed']}"
                n, t = row["n"], row["args"]["T_train"]
            print(title, path, flush=True)
            scores = fn(path, row, x, y, args)
            local, final = compose(fn, path, row, x, args)
            combined = float(np.mean(final == y[:, -1]))
            points = [(8,8), (16,16), (24,24), (32,16), (32,32)]
            values = [scores[depth-1,length-1] if depth <= args.loops else ""
                      for length, depth in points]
            writer.writerow([path.stem, title, engine, args.seed, args.samples, *values, combined])
            f.flush()
            for (length, depth), value in zip(points, values):
                if value != "":
                    print(f"  Direct L={length:2} T={depth:2}  {value:.2%}")
            print(f"  Composed L=32       {combined:.2%}")
            stem = args.out / path.stem
            with stem.with_suffix(".csv").open("x", newline="") as detail:
                csv.writer(detail).writerows([["loop", "prefix_length", "last_accuracy"]] +
                    [[i+1, j+1, v] for (i, j), v in np.ndenumerate(scores)])
            np.savez_compressed(args.out / (path.stem + "_composition.npz"),
                                x=x, target=y[:, -1], predicted_blocks=local, prediction=final)
            save_chart(scores, stem, title, args.samples, engine, n, t)
    print("Saved measurements in", args.out)


if __name__ == "__main__":
    main()
