"""
rotloop.py -- input-dependent conformal rotations in a weight-tied (looped) transformer.
Task: group word problems (predict the running product x_1*x_2*...*x_t at every position).
One file: tasks, model, training, eval, diagnostics.

  python rotloop.py --cell static_rot --group s5 --n 32 --seed 0
  python rotloop.py --bench 30 --cell dynA_rot --group s5 --n 64 --T_train 32   # Day 0: s/step + VRAM

Cells. The 2x2 is {static, dyn} x {rot, norot}. Every cell is a flag on ONE module (Transition),
and the shared weights are built before it, so with the same seed everything else is identical.
  diag          per-coordinate decay, no rotation (Parcae-style baseline)
  static_norot  G groups of tied decay, no rotation
  static_rot    + fixed rotation per 2-D plane              (Rotate-the-Loop baseline)
  dynA_norot    like static_norot, decay timescale from the token   (control: gating without rotation)
  dynA_rot      like static_rot,   timescale from the token         (Variant A)
  dynB_rot      like static_rot,   per-plane angle offset from the token (Variant B)
  house2        static decay + 2 input-dependent Householder steps  (control; run it last)
Every dynamic router is zero-initialised, so each dynamic cell starts exactly at its static twin.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CELLS = {
    "diag":         dict(mode="diag"),
    "static_norot": dict(mode="grp", rot=False, dyn="none"),
    "static_rot":   dict(mode="grp", rot=True,  dyn="none"),
    "dynA_norot":   dict(mode="grp", rot=False, dyn="time"),
    "dynA_rot":     dict(mode="grp", rot=True,  dyn="time"),
    "dynB_rot":     dict(mode="grp", rot=True,  dyn="angle"),
    "house2":       dict(mode="house", rot=False, dyn="none"),
}


# ------------------------------------------------------------------ tasks
def _parity(p):
    return sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j]) % 2


def make_group(name):
    """name in s3, s4, s5, a5. Returns (mul, ident): mul[a, b] = index of a∘b (apply b first)."""
    k = int(name[1])
    perms = list(itertools.permutations(range(k)))
    if name[0] == "a":
        perms = [p for p in perms if _parity(p) == 0]
    idx = {p: i for i, p in enumerate(perms)}
    mul = torch.empty(len(perms), len(perms), dtype=torch.long)
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            mul[i, j] = idx[tuple(p[q[x]] for x in range(k))]
    return mul, idx[tuple(range(k))]


def word_batch(mul, ident, B, L, gen):
    """Random words x [B, L] of group elements; y[:, t] = x_0 * ... * x_t (running product)."""
    x = torch.randint(0, mul.shape[0], (B, L), generator=gen)
    s = torch.full((B,), ident, dtype=torch.long)
    ys = []
    for t in range(L):
        s = mul[s, x[:, t]]
        ys.append(s)
    return x, torch.stack(ys, 1)


# ------------------------------------------------------------------ model
def sp_inv(y):  # inverse softplus
    return y + torch.log(-torch.expm1(-y))


class RMSNorm(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.w = nn.Parameter(torch.ones(d))

    def forward(s, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * s.w


def rope(x):  # x [B, H, L, Dh]
    L, Dh = x.shape[-2], x.shape[-1]
    inv = 1.0 / (10000.0 ** (torch.arange(0, Dh, 2, device=x.device, dtype=torch.float32) / Dh))
    ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Layer(nn.Module):
    def __init__(s, d, heads):
        super().__init__()
        s.h = heads
        s.n1, s.n2 = RMSNorm(d), RMSNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.up, s.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(s, x):
        B, L, d = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + s.o(a.transpose(1, 2).reshape(B, L, d))
        return x + s.down(F.gelu(s.up(s.n2(x))))


class Transition(nn.Module):
    """h -> A(e) h and the per-coordinate injection scale. Runs in fp32.
    A is built from P = d/2 two-dimensional planes: A = blockdiag_i( c_g(i) * R(theta_i) ),
        Delta_g = softplus(delta_g [+ router(e)]),  c_g = exp(-softplus(gamma_g) * Delta_g),
        theta_i = omega_i * Delta_g(i) [+ angle offset(e)].
    e is the loop-invariant embedding of the token at that position (computed once, not the loop state)."""

    def __init__(s, d, mode="grp", G=2, rot=True, dyn="none", rank=8, dtheta_max=0.5,
                 n_h=2, omega_max=4.0, theta_max=0.0):
        super().__init__()
        assert d % 2 == 0
        if theta_max < 0:
            raise ValueError("theta_max must be >= 0 radians; use 0 to disable the bound")
        s.d, s.mode, s.rot, s.dyn, s.dtheta_max = d, mode, rot, dyn, dtheta_max
        # 0 preserves the original unbounded parameterization. A positive value
        # bounds the FINAL effective per-step angle after all angle terms are added.
        s.theta_max = float(theta_max)
        assert not (dyn == "angle" and not rot)
        lo, hi = math.log(0.02), math.log(0.5)  # slow ... fast timescales
        if mode == "diag":
            s.gamma = nn.Parameter(torch.zeros(d))
            s.delta = nn.Parameter(sp_inv(torch.exp(torch.linspace(lo, hi, d))))
            return
        P = d // 2
        assert P % G == 0
        s.P = P
        s.register_buffer("gidx", torch.arange(P) * G // P)  # plane -> group (contiguous blocks)
        s.gamma = nn.Parameter(torch.zeros(G))
        s.delta = nn.Parameter(sp_inv(torch.exp(torch.linspace(lo, hi, G))))
        s.omega = nn.Parameter(torch.exp(torch.linspace(math.log(0.25), math.log(omega_max), P // G)).repeat(G))
        if dyn == "time":  # Variant A: per-group timescale from the token
            s.rt = nn.Linear(d, G, bias=False)
            nn.init.zeros_(s.rt.weight)
        elif dyn == "angle":  # Variant B: per-plane angle offset from the token (low rank)
            s.ra1, s.ra2 = nn.Linear(d, rank, bias=False), nn.Linear(rank, P, bias=False)
            nn.init.zeros_(s.ra2.weight)
        if mode == "house":  # control: n_h generalized Householders, ~identity at init
            s.n_h = n_h
            s.v0 = nn.Parameter(torch.randn(n_h, d) / math.sqrt(d))
            s.vW = nn.Parameter(torch.randn(n_h, rank, d) / math.sqrt(d))
            s.vU = nn.Parameter(torch.zeros(n_h, d, rank))
            s.bw = nn.Parameter(torch.zeros(n_h, d))
            s.bb = nn.Parameter(torch.full((n_h,), -4.0))

    @staticmethod
    def _abl(r, ablate):  # diagnostics: 'zero' = switch router off, 'mean' = same value at every position
        if ablate == "zero":
            return torch.zeros_like(r)
        if ablate == "mean":
            return r.mean(dim=1, keepdim=True).expand_as(r)
        return r

    def plane_params(s, e, ablate=None):
        dg = s.delta
        if s.dyn == "time":
            dg = dg + s._abl(s.rt(e), ablate)  # [B, L, G]
        Dg = F.softplus(dg)
        cg = torch.exp(-F.softplus(s.gamma) * Dg)
        Dp, cp = Dg[..., s.gidx], cg[..., s.gidx]  # [P] (static) or [B, L, P]
        th = s.omega * Dp if s.rot else torch.zeros_like(Dp)
        if s.dyn == "angle":
            th = th + s._abl(s.dtheta_max * torch.tanh(s.ra2(s.ra1(e))), ablate)

        # IMPORTANT: omega_max only controls initialization. It does NOT constrain
        # the learned product omega * Delta. This optional tanh is applied to the
        # complete effective angle, including any dynamic angle offset, so the
        # actual angle used by sin/cos always stays strictly inside +/- theta_max.
        if s.theta_max > 0 and s.rot:
            th = s.theta_max * torch.tanh(th / s.theta_max)
        return cp, th, Dp

    def reflect(s, h, e):
        for j in range(s.n_h):
            v = s.v0[j] + (e @ s.vW[j].T) @ s.vU[j].T  # [B, L, d], low-rank input dependence
            beta = 2 * torch.sigmoid(e @ s.bw[j] + s.bb[j])  # [B, L], in (0, 2); 2 = full reflection
            coef = beta * (v * h).sum(-1) / ((v * v).sum(-1) + 1e-6)
            h = h - coef.unsqueeze(-1) * v
        return h

    def forward(s, h, e, ablate=None):
        with torch.autocast(device_type=h.device.type, enabled=False):
            h, e = h.float(), e.float()
            if s.mode == "diag":
                D = F.softplus(s.delta)
                return torch.exp(-F.softplus(s.gamma) * D) * h, D
            if s.mode == "house":
                h = s.reflect(h, e)
            cp, th, Dp = s.plane_params(e, ablate)
            a, b = h[..., 0::2], h[..., 1::2]  # plane i = coordinates (2i, 2i+1)
            cs, sn = torch.cos(th), torch.sin(th)
            out = torch.stack((cp * (cs * a - sn * b), cp * (sn * a + cs * b)), -1).flatten(-2)
            sc = Dp.unsqueeze(-1).expand(*Dp.shape, 2).flatten(-2)
            return out, sc


class Looped(nn.Module):
    """h_{k+1} = Block( A(e) h_k + Delta * B e ),  k = 0..T-1,  h_0 = 0.  Loss/readout on h_T only."""

    def __init__(s, ncls, d=256, heads=4, layers=2, prelude=0, G=2, rank=8,
                 cell=None, omega_max=4.0, theta_max=0.0):
        super().__init__()
        s.emb = nn.Embedding(ncls, d)
        s.pre = Layer(d, heads) if prelude else None
        s.layers = nn.ModuleList([Layer(d, heads) for _ in range(layers)])
        s.B = nn.Linear(d, d, bias=False)
        s.norm, s.head = RMSNorm(d), nn.Linear(d, ncls, bias=False)
        s.trans = Transition(d, G=G, rank=rank, omega_max=omega_max, theta_max=theta_max,
                             **(cell or CELLS["static_rot"]))  # built last on purpose

    def embed(s, x):
        e = s.emb(x)
        return s.pre(e) if s.pre is not None else e

    def core(s, z):
        for layer in s.layers:
            z = layer(z)
        return z

    def forward(s, x, T, ablate=None, ckpt=False):
        e = s.embed(x)
        u = s.B(e)
        h = torch.zeros_like(e)
        for _ in range(T):
            Ah, sc = s.trans(h, e, ablate)
            z = Ah + sc * u
            h = checkpoint(s.core, z, use_reentrant=False) if (ckpt and s.training) else s.core(z)
        return s.head(s.norm(h))


# ------------------------------------------------------------------ training / eval
def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cell", default="static_rot", choices=list(CELLS))
    p.add_argument("--group", default="s3", choices=["s3", "s4", "s5", "a5"])
    p.add_argument("--n", type=int, default=32, help="word length at the end of the curriculum / eval")
    p.add_argument("--n_min", type=int, default=4, help="curriculum start length")
    p.add_argument("--curr_frac", type=float, default=0.3, help="fraction of steps ramping n_min -> n (0 = off)")
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--prelude", type=int, default=0, help="1 = one causal layer before e is formed")
    p.add_argument("--G", type=int, default=2)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--omega_max", type=float, default=4.0,
                   help="top of the INITIAL frequency range; by itself this is not an angle bound")
    p.add_argument("--theta_max", type=float, default=0.0,
                   help="optional hard effective-angle bound in radians; 0 preserves the original unbounded behavior")
    p.add_argument("--T_train", type=int, default=16)
    p.add_argument("--T_rand", type=int, default=1, help="1: T~Poisson(T_train/2) clipped to [2,T_train]; 0: fixed")
    p.add_argument("--T_eval", default="16,32,48")
    p.add_argument("--eval_len", default="", help="comma list of eval word lengths (default: n)")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", type=int, default=0, help="1 = gradient checkpointing per loop step (saves VRAM)")
    p.add_argument("--eval_batches", type=int, default=16)
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results.jsonl")
    p.add_argument("--label", default="", help="name for this variant in analyze.py (e.g. rot_w08); default = the cell name")
    p.add_argument("--save", type=int, default=1, help="1 = save final weights to ckpts/<run_id>.pt")
    p.add_argument("--load", default="", help="path to saved weights: skip training, just evaluate (same model flags!)")
    p.add_argument("--bench", type=int, default=0, help="time N training steps, print s/step + peak VRAM, exit")
    return p.parse_args(argv)


def run_id(a):
    skip = {"out", "device", "bench", "log_every", "save"}
    d = {k: v for k, v in sorted(vars(a).items()) if k not in skip}
    if d.get("omega_max") == 4.0:  # default: keep ids of runs made before these flags existed
        d.pop("omega_max")
    if d.get("theta_max", 0.0) == 0.0:  # preserve IDs of all legacy unbounded runs
        d.pop("theta_max", None)
    if not d.get("label"):
        d.pop("label", None)
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


def pick_device(a):
    if a.device != "auto":
        return torch.device(a.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build(a, dev):
    torch.manual_seed(a.seed)
    mul, ident = make_group(a.group)
    model = Looped(mul.shape[0], a.d, a.heads, a.layers, a.prelude, a.G, a.rank,
                   CELLS[a.cell], a.omega_max, a.theta_max).to(dev)
    return model, mul, ident


def make_opt(model, a):
    dec = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.startswith("trans.")]
    nod = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and not n.startswith("trans."))]
    return torch.optim.AdamW([{"params": dec, "weight_decay": a.wd}, {"params": nod, "weight_decay": 0.0}],
                             lr=a.lr, betas=(0.9, 0.95))


def lr_at(step, steps, lr, warm=200):
    if step < warm:
        return lr * (step + 1) / warm
    p = (step - warm) / max(1, steps - warm)
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * p)))


def cur_len(step, a):
    if a.curr_frac <= 0 or a.n_min >= a.n:
        return a.n
    f = min(1.0, step / (a.curr_frac * a.steps))
    return int(round(a.n_min + f * (a.n - a.n_min)))


def sample_T(a, rng):
    if not a.T_rand:
        return a.T_train
    t = int(torch.poisson(torch.tensor(a.T_train / 2.0), generator=rng).item())
    return min(a.T_train, max(2, t))


def train_step(model, opt, x, y, T, a, dev, ncls):
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        logits = model(x, T, ckpt=bool(a.ckpt))
    loss = F.cross_entropy(logits.float().reshape(-1, ncls), y.reshape(-1))
    acc = (logits.argmax(-1) == y)[:, -1].float().mean().detach()  # last-token train accuracy, stays on device
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss, acc


@torch.no_grad()
def evaluate(model, mul, ident, n, T, a, dev, ablate=None):
    model.eval()
    gen = torch.Generator().manual_seed(10_000 + a.seed)  # same eval words for every cell with this seed
    last = allpos = tot = 0.0
    for _ in range(a.eval_batches):
        x, y = word_batch(mul, ident, a.bs, n, gen)
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            pred = model(x, T, ablate).argmax(-1)
        ok = (pred == y).float()
        last += ok[:, -1].sum().item()
        allpos += ok.mean(1).sum().item()
        tot += x.shape[0]
    model.train()
    return {"last": last / tot, "all": allpos / tot}


@torch.no_grad()
def angle_spread(model, mul, ident, a, dev):
    """Std (over positions and sequences) of the per-plane angle, averaged over planes. 0 for static cells.
    Two positions with different angles drift apart by ~spread radians per loop step."""
    gen = torch.Generator().manual_seed(777)
    x, _ = word_batch(mul, ident, a.bs, a.n, gen)
    e = model.embed(x.to(dev)).float()
    _, th, _ = model.trans.plane_params(e)
    return float(th.expand(*e.shape[:2], -1).std(dim=(0, 1)).mean())


@torch.no_grad()
def transition_diagnostics(model, mul, ident, a, dev):
    """Record learned decay and effective angle values for reproducible analysis."""
    tr = model.trans
    info = {"theta_max_configured_rad": float(tr.theta_max)}
    if tr.mode == "diag":
        return info

    info["delta_softplus"] = F.softplus(tr.delta.detach()).cpu().tolist()
    info["gamma_softplus"] = F.softplus(tr.gamma.detach()).cpu().tolist()
    info["decay_by_group"] = torch.exp(-F.softplus(tr.gamma.detach()) * F.softplus(tr.delta.detach())).cpu().tolist()
    info["omega_min"] = float(tr.omega.detach().min())
    info["omega_max"] = float(tr.omega.detach().max())

    gen = torch.Generator().manual_seed(778)
    x, _ = word_batch(mul, ident, min(a.bs, 32), a.n, gen)
    e = model.embed(x.to(dev)).float()
    _, th, _ = tr.plane_params(e)
    info["effective_angle_max_abs_rad"] = float(th.abs().max())
    info["effective_angle_max_abs_deg"] = float(th.abs().max() * (180.0 / math.pi))
    info["effective_angle_mean_abs_rad"] = float(th.abs().mean())
    return info


def train(a):
    dev = pick_device(a)
    model, mul, ident = build(a, dev)
    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=dev))
    ncls = mul.shape[0]
    opt = make_opt(model, a)
    gen = torch.Generator().manual_seed(a.seed)  # data stream: identical across cells for a given seed
    rng = torch.Generator().manual_seed(a.seed + 1)
    n_tr = sum(p.numel() for n_, p in model.named_parameters() if n_.startswith("trans."))
    n_all = sum(p.numel() for p in model.parameters())
    t0, curve = time.time(), []
    ema = torch.zeros((), device=dev)  # EMA of last-token train accuracy at the current length
    model.train()
    for step in range(0 if a.load else a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr)
        L = cur_len(step, a)
        T = sample_T(a, rng)
        x, y = word_batch(mul, ident, a.bs, L, gen)
        loss, acc = train_step(model, opt, x.to(dev), y.to(dev), T, a, dev, ncls)
        ema = 0.98 * ema + 0.02 * acc
        if step % a.log_every == 0 or step == a.steps - 1:
            ls = loss.item()
            solved = max(0.0, L * (1 - ls / math.log(ncls)))  # rough: solved positions have ~0 loss, the rest ~ln|G|
            curve.append((step, round(ls, 4), L, round(ema.item(), 3)))
            print(f"[{a.cell} s{a.seed}] step {step} loss {ls:.4f} (~{solved:.1f}/{L} positions solved) "
                  f"T {T} train-last-acc {ema.item():.2f} ({time.time() - t0:.0f}s)", flush=True)
    train_s = time.time() - t0
    ckpt = ""
    if a.save and not a.load:
        os.makedirs("ckpts", exist_ok=True)
        ckpt = os.path.join("ckpts", run_id(a) + ".pt")
        torch.save(model.state_dict(), ckpt)
        print(f"saved {ckpt}")

    Ts = [int(t) for t in a.T_eval.split(",")]
    lens = [int(t) for t in a.eval_len.split(",")] if a.eval_len else [a.n]
    ev = {f"T{T}_len{L}": evaluate(model, mul, ident, L, T, a, dev) for T in Ts for L in lens}
    diag = {"params_trans": n_tr, "params_all": n_all}
    diag["transition"] = transition_diagnostics(model, mul, ident, a, dev)
    if CELLS[a.cell].get("dyn", "none") != "none":
        diag["angle_spread"] = angle_spread(model, mul, ident, a, dev)
        for ab in ("zero", "mean"):  # router off / router replaced by its per-sequence mean
            diag[f"ablate_{ab}"] = evaluate(model, mul, ident, a.n, a.T_train, a, dev, ablate=ab)
    res = dict(run_id=run_id(a), cell=a.cell, group=a.group, n=a.n, seed=a.seed, steps=a.steps,
               args=vars(a), eval=ev, diag=diag, train_s=round(train_s, 1), curve=curve, ckpt=ckpt, label=a.label)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps({"cell": a.cell, "seed": a.seed, "eval": ev, "diag": diag}, indent=None))
    return res


def bench(a):
    """Day-0 gate: worst-case step time and VRAM (longest word, deepest loop), projected to --steps."""
    dev = pick_device(a)
    model, mul, ident = build(a, dev)
    opt = make_opt(model, a)
    gen = torch.Generator().manual_seed(0)
    x, y = word_batch(mul, ident, a.bs, a.n, gen)
    x, y = x.to(dev), y.to(dev)
    for _ in range(3):  # warm-up
        train_step(model, opt, x, y, a.T_train, a, dev, mul.shape[0])
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(a.bench):
        train_step(model, opt, x, y, a.T_train, a, dev, mul.shape[0])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sp = (time.time() - t0) / a.bench
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
    print(f"{sp:.3f} s/step | peak VRAM {mem:.2f} GiB | worst case n={a.n}, T={a.T_train}, bs={a.bs}")
    print(f"projected {a.steps * sp / 3600:.1f} h per run for {a.steps} steps (real runs are faster: "
          f"length ramps up and T is sampled below T_train)")


if __name__ == "__main__":
    args = get_args()
    bench(args) if args.bench else train(args)
