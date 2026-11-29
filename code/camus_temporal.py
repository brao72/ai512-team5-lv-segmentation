#!/usr/bin/env python3
"""
Temporal Mamba U-Net (TM-UNet) for CAMUS LV segmentation — ED/ES-anchored bidirectional temporal
state-space modelling + semi-supervised physiological loss on the unannotated frames.

Input: the whole ED->ES half-sequence of one view (oriented with Info_*.cfg so frame 0 = ED, last = ES).
  * Per-frame convolutional U-Net encoder/decoder (same blocks as the baseline).
  * At chosen deep levels (default 1/8 and 1/16), every spatial position's features are scanned
    across time by a forward (ED->ES) and a backward (ES->ED) Mamba, added residually.
  * Supervision: CE + Dice on the two expert-labelled frames (ED, ES) only.
  * Semi-supervised temporal loss on ALL frames, using the soft LV area A_t (normalised by its mean):
        L_temp = w_s * mean((a_{t+1} - 2 a_t + a_{t-1})^2)  +  w_m * mean(relu(a_{t+1} - a_t - eps))
    (smooth area curve; LV must not grow during ejection).
Evaluation: identical to the baseline (ED/ES at native resolution, mm, same 11 metrics, same post-
processing), plus temporal consistency on every consecutive frame of the test sequences.

Ablation switches:  --temporal_levels ""  (no temporal Mamba)   --lam_temp 0  (no temporal loss)

Usage:
    python camus_temporal.py --data camus/database_nifti --split_dir camus/database_split \
        --epochs 40 --bs 2 --out runs/temporal_official
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camus_unet_baseline as B  # noqa: E402
import camus_mamba as M  # noqa: E402

SIZE = B.SIZE
MAX_TRAIN_FRAMES = 24
REF_T = 19            # median ED->ES clip length in CAMUS: the cardiac-phase clock is 1.0 for a median clip at stride 1

_chunked_scan = M.selective_scan


def selective_scan_short(x, delta, A, Bm, Cm, D, chunk=16):
    """Step-by-step scan for short sequences (time axis, L ~ 10-40). Only the per-step state
    (n_seq, Di, N) is kept, instead of ~10 full (n_seq, L, Di, N) tensors in the chunked version."""
    L = x.shape[1]
    if L > 64:
        return _chunked_scan(x, delta, A, Bm, Cm, D, chunk)
    h = x.new_zeros(x.shape[0], x.shape[2], A.shape[1])
    ys = []
    for t in range(L):
        dt = delta[:, t].unsqueeze(-1)                                   # (n, Di, 1)
        h = torch.exp(dt * A) * h + dt * Bm[:, t].unsqueeze(1) * x[:, t].unsqueeze(-1)
        ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, 1) + x * D


M.selective_scan = selective_scan_short   # MambaTorch looks this name up at call time


# ----------------------------------------------------------------------------- data
def load_sequences(root, pids, cache=None):
    """Returns a list of dicts, one per (patient, view), with the oriented sequence at 256x256 (uint8)."""
    if cache and os.path.exists(cache):
        recs = torch.load(cache, weights_only=False)
        have = {r["pid"] for r in recs}
        if set(pids) <= have:
            return [r for r in recs if r["pid"] in set(pids)]
    recs = []
    for k, pid in enumerate(sorted(pids)):
        pdir = os.path.join(root, pid)
        for v in B.VIEWS:
            info = B.parse_cfg(os.path.join(pdir, f"Info_{v}.cfg"))
            seq, sp = B.read_image(B.find_file(pdir, f"{pid}_{v}_half_sequence"))
            ed_i, es_i = int(info["ED"]) - 1, int(info["ES"]) - 1
            if ed_i > es_i:                                   # 21/1000 sequences are stored ES->ED
                seq = seq[::-1]
            gq = B.find_file(pdir, f"{pid}_{v}_half_sequence_gt")
            gseq = None
            if gq:
                gseq, _ = B.read_image(gq)
                if ed_i > es_i:
                    gseq = gseq[::-1]
                gseq = (gseq == 1)
            ed_img, ed_sp = B.read_image(B.find_file(pdir, f"{pid}_{v}_ED"))
            es_img, _ = B.read_image(B.find_file(pdir, f"{pid}_{v}_ES"))
            ed_gt, _ = B.read_image(B.find_file(pdir, f"{pid}_{v}_ED_gt"))
            es_gt, _ = B.read_image(B.find_file(pdir, f"{pid}_{v}_ES_gt"))
            assert seq.shape[1:] == ed_gt.shape, f"{pid} {v}: sequence/GT shape mismatch"
            x = torch.from_numpy(B.normalize(np.ascontiguousarray(seq)))[:, None]
            x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
            y = torch.from_numpy(np.stack([ed_gt, es_gt]).astype(np.float32))[:, None]
            y = F.interpolate(y, size=(SIZE, SIZE), mode="nearest")[:, 0].to(torch.uint8)
            recs.append(dict(pid=pid, view=v, quality=info.get("ImageQuality", "?"),
                             x=(x[:, 0] * 255).round().to(torch.uint8), y=y,
                             spacing=tuple(ed_sp[-2:]), native_shape=ed_gt.shape,
                             ed_img=ed_img, es_img=es_img, ed_gt=ed_gt.astype(np.uint8),
                             es_gt=es_gt.astype(np.uint8),
                             gseq=np.packbits(gseq, axis=-1) if gseq is not None else None,
                             gseq_w=ed_gt.shape[1]))
        if (k + 1) % 50 == 0:
            print(f"  loaded {k + 1}/{len(pids)} patients", flush=True)
    if cache:
        old = torch.load(cache, weights_only=False) if os.path.exists(cache) else []
        keep = {(r["pid"], r["view"]) for r in recs}
        torch.save([r for r in old if (r["pid"], r["view"]) not in keep] + recs, cache)
    return recs


def frame_indices(T, train):
    stride = 1
    if train:
        stride = max(random.choice([1, 2]), -(-T // MAX_TRAIN_FRAMES))
    idx = list(range(0, T, stride))
    if idx[-1] != T - 1:
        idx.append(T - 1)
    return idx


def augment_clips(xs, ys, lengths):
    """Same random affine + gamma for every frame of a clip (and its two label maps)."""
    nb, dev = len(lengths), xs.device
    u = lambda: torch.rand(nb, device=dev) * 2 - 1
    ang, sc, tx, ty = u() * np.deg2rad(10), 1 + u() * 0.1, u() * 0.05, u() * 0.05
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)
    L = torch.tensor(lengths, device=dev)
    gx = F.affine_grid(theta.repeat_interleave(L, 0), list(xs.shape), align_corners=False)
    xs = F.grid_sample(xs, gx, mode="bilinear", padding_mode="zeros", align_corners=False)
    gy = F.affine_grid(theta.repeat_interleave(2, 0), [ys.shape[0], 1, SIZE, SIZE], align_corners=False)
    ys = F.grid_sample(ys[:, None].float(), gy, mode="nearest", align_corners=False)[:, 0].long()
    gamma = torch.exp(u() * 0.3).repeat_interleave(L, 0).view(-1, 1, 1, 1)
    return xs.clamp(0, 1) ** gamma, ys


def phase_clock(idx, t_full):
    """Fraction of the ED->ES contraction covered around each sampled frame, scaled so that a median-length
    clip sampled at stride 1 gives 1.0. Per-token value = mean of the gaps to its neighbours (symmetric, so the
    same clock serves the forward and the backward scan)."""
    idx = np.asarray(idx, float)
    if len(idx) < 2:
        return np.ones(len(idx), np.float32)
    g = np.diff(idx)
    tok = np.empty(len(idx))
    tok[0], tok[-1] = g[0], g[-1]
    tok[1:-1] = (g[:-1] + g[1:]) / 2
    return (tok * (REF_T - 1) / max(t_full - 1, 1)).astype(np.float32)


def make_batch(recs, dev, train):
    xs, ys, lengths, clocks = [], [], [], []
    for r in recs:
        idx = frame_indices(r["x"].shape[0], train)
        xs.append(r["x"][idx])
        ys.append(r["y"])
        lengths.append(len(idx))
        clocks.append(torch.from_numpy(phase_clock(idx, r["x"].shape[0])).to(dev))
    xs = torch.cat(xs).to(dev, non_blocking=True).float().div_(255)[:, None]
    ys = torch.cat(ys).to(dev, non_blocking=True).long()
    if train:
        xs, ys = augment_clips(xs, ys, lengths)
    return xs, ys, lengths, clocks


# ----------------------------------------------------------------------------- model
class TemporalMamba(nn.Module):
    """Bidirectional Mamba across time, applied independently at every spatial position."""

    def __init__(self, c, clock=False):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.fwd = M.make_mamba(c)
        self.bwd = M.make_mamba(c)
        self.gamma = nn.Parameter(torch.full((c,), 0.1))   # small residual scale: start close to U-Net
        self.clock = clock
        if clock:
            if M.MambaCUDA is not None:
                raise RuntimeError("the cardiac-phase clock needs the pure-PyTorch Mamba (uninstall mamba_ssm)")
            # Δ_t = softplus(.) * (1 + kappa * (phase_t - 1)); kappa = 1 is a pure physical clock, 0 ignores it
            self.kappa = nn.Parameter(torch.ones(1))

    def _scan(self, s, sc=None):
        s = self.norm(s)
        if sc is None:
            return self.fwd(s) + self.bwd(s.flip(1)).flip(1)
        k = (1 + self.kappa * (sc - 1)).clamp(min=0.05).unsqueeze(0)          # (1, T)
        return self.fwd(s, dt_scale=k) + self.bwd(s.flip(1), dt_scale=k.flip(1)).flip(1)

    def forward(self, f, lengths, clocks=None):              # f: (sum T, C, H, W)
        out = []
        for n, clip in enumerate(torch.split(f, lengths, 0)):
            T, C, H, W = clip.shape
            s = clip.permute(2, 3, 0, 1).reshape(H * W, T, C)   # one sequence per pixel position
            sc = None
            if self.clock:   # default (inference): whole clip at stride 1
                sc = clocks[n] if clocks is not None else torch.from_numpy(phase_clock(range(T), T)).to(f.device)
            if self.training:
                y = checkpoint(self._scan, s, sc, use_reentrant=False)
            else:
                y = self._scan(s, sc)
            out.append(clip + (y * self.gamma).reshape(H, W, T, C).permute(2, 3, 0, 1))
        return torch.cat(out)


class TemporalMambaUNet(nn.Module):
    def __init__(self, cin=1, ncls=B.NCLS, base=16, depth=4, temporal_levels=(3, 4), clock=False):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([B.conv_block(cin, ch[0])] +
                                 [B.conv_block(ch[i], ch[i + 1]) for i in range(depth)])
        self.temporal = nn.ModuleDict({str(l): TemporalMamba(ch[l], clock) for l in temporal_levels})
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([B.conv_block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], ncls, 1)

    def forward(self, x, lengths, clocks=None):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            if str(i) in self.temporal:
                x = self.temporal[str(i)](x, lengths, clocks)
            skips.append(x)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


# ----------------------------------------------------------------------------- losses
def endpoints(lengths, device):
    starts = torch.tensor([0] + list(np.cumsum(lengths)[:-1]), device=device)
    ends = starts + torch.tensor(lengths, device=device) - 1
    return torch.stack([starts, ends], 1).reshape(-1)       # ED0, ES0, ED1, ES1, ...


def temporal_loss(logits, lengths, w_s, w_m, eps=0.02, w_myo=0.0, myo_tol=0.05):
    """Physiology-informed loss on every frame (labelled or not):
    LV cavity area: smooth (2nd difference) and not growing during ejection (monotonicity);
    myocardium area: conserved (incompressible tissue) within ±myo_tol of its clip mean."""
    prob = logits.softmax(1)
    area = prob[:, 1].mean((1, 2))
    myo = prob[:, 2].mean((1, 2)) if w_myo > 0 else None
    ls, lm, lc, n = 0.0, 0.0, 0.0, 0
    for k, a in enumerate(torch.split(area, lengths)):
        if len(a) < 3:
            continue
        a = a / (a.mean() + 1e-6)
        ls = ls + ((a[2:] - 2 * a[1:-1] + a[:-2]) ** 2).mean()
        lm = lm + F.relu(a[1:] - a[:-1] - eps).mean()
        if myo is not None:
            m = torch.split(myo, lengths)[k]
            m = m / (m.mean() + 1e-6)
            lc = lc + (F.relu((m - 1).abs() - myo_tol) ** 2).mean()
        n += 1
    return (w_s * ls + w_m * lm + w_myo * lc) / max(n, 1)


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def run_sequence(model, r, dev):
    xs, _, lengths, clocks = make_batch([r], dev, train=False)
    with B.amp(dev):
        return model(xs, lengths, clocks).float()                    # (T, 4, 256, 256)


@torch.no_grad()
def val_dice(model, recs, dev):
    model.eval()
    ds = []
    for r in recs:
        lg = run_sequence(model, r, dev)
        p = lg[[0, -1]].argmax(1) == 1
        g = r["y"].to(dev) == 1
        ds += ((2 * (p & g).sum((1, 2)) + 1e-6) / (p.sum((1, 2)) + g.sum((1, 2)) + 1e-6)).tolist()
    return float(np.mean(ds))


def train(model, tr, va, args, dev):
    steps = max(1, len(tr) // args.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps)
    scaler = torch.amp.GradScaler("cuda", enabled=B.amp_dtype(dev) == torch.float16)
    best, best_state, t0 = -1.0, None, time.time()
    for ep in range(args.epochs):
        model.train()
        random.shuffle(tr)
        tot_s, tot_t = 0.0, 0.0
        for i in range(steps):
            xs, ys, lengths, clocks = make_batch(tr[i * args.bs:(i + 1) * args.bs], dev, train=True)
            with B.amp(dev):
                out = model(xs, lengths, clocks)
            out = out.float()
            lab = out[endpoints(lengths, dev)]
            sup = F.cross_entropy(lab, ys) + B.dice_loss(lab, ys)
            tl = (temporal_loss(out, lengths, args.w_smooth, args.w_mono, w_myo=args.w_myo, myo_tol=args.myo_tol)
                  if args.lam_temp > 0 else out.new_zeros(()))
            loss = sup + args.lam_temp * tl
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_s += sup.item()
            tot_t += float(tl.detach()) if torch.is_tensor(tl) else float(tl)
        vd = val_dice(model, va, dev)
        if vd > best:
            best = vd
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1:3d}/{args.epochs}  sup {tot_s / steps:.4f}  temp {tot_t / steps:.4f}  "
              f"val LV Dice {vd:.4f}  best {best:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    model.load_state_dict(best_state)
    return time.time() - t0, best


def curve_stats(a):
    a = np.asarray(a, float)
    m = a.mean() + 1e-8
    jitter = float(np.mean(np.abs(np.diff(a, 2))) / m * 100) if len(a) > 2 else np.nan
    viol = float(np.mean(np.diff(a) > 0.02 * m) * 100) if len(a) > 1 else np.nan
    return jitter, viol


@torch.no_grad()
def evaluate(model, recs, dev):
    model.eval()
    rows, trows, figrecs, n_frames, t_inf = [], [], [], 0, 0.0
    for r in recs:
        B.sync(dev)
        t0 = time.perf_counter()
        lg = run_sequence(model, r, dev)
        B.sync(dev)
        t_inf += time.perf_counter() - t0
        n_frames += lg.shape[0]
        H, W = r["native_shape"]
        up = F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False).argmax(1) == 1
        preds = [B.postprocess(p) for p in up.cpu().numpy()]
        for ph, pred, gt, img in (("ED", preds[0], r["ed_gt"], r["ed_img"]), ("ES", preds[-1], r["es_gt"], r["es_img"])):
            m = B.lv_metrics(pred, gt == 1, r["spacing"])
            m.update(pid=r["pid"], view=r["view"], phase=ph, quality=r["quality"])
            rows.append(m)
            figrecs.append(dict(pid=r["pid"], view=r["view"], phase=ph, quality=r["quality"], img=img,
                                gt=gt, spacing=r["spacing"], pred=pred))
        px = float(np.prod(r["spacing"]))
        area = [p.sum() * px for p in preds]
        t = dict(pid=r["pid"], view=r["view"], quality=r["quality"], n_frames=len(preds))
        t["jitter_pred"], t["viol_pred"] = curve_stats(area)
        if r["gseq"] is not None:
            g = np.unpackbits(r["gseq"], axis=-1, count=r["gseq_w"]).astype(bool)
            t["jitter_ref"], t["viol_ref"] = curve_stats([x.sum() * px for x in g])
            t["dice_all_frames_vs_pseudo"] = float(np.mean(
                [2 * (p & q).sum() / max(p.sum() + q.sum(), 1) for p, q in zip(preds, g)]))
        t["area_pred"] = [float(a) for a in area]
        trows.append(t)
    return rows, trows, figrecs, t_inf / max(n_frames, 1) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=2, help="sequences per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--temporal_levels", default="3,4", help='e.g. "3,4", "4", or "" for none')
    ap.add_argument("--lam_temp", type=float, default=1.0, help="0 disables the temporal loss")
    ap.add_argument("--w_smooth", type=float, default=10.0)
    ap.add_argument("--w_mono", type=float, default=1.0)
    ap.add_argument("--w_myo", type=float, default=0.0, help="N1: myocardial area conservation weight (0 = off)")
    ap.add_argument("--myo_tol", type=float, default=0.05, help="N1: tolerance, from expert ES/ED myocardium ratio")
    ap.add_argument("--clock", choices=["none", "phase"], default="none", help="N2: cardiac-phase clock on Mamba's Δ")
    ap.add_argument("--init", default=None, help="warm-start from a saved model.pt (fine-tune with a fresh schedule)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_patients", type=int, default=None)
    ap.add_argument("--cache", default="camus_seq_cache.pt")
    ap.add_argument("--out", default="runs/temporal_official")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("Mamba backend:", "mamba_ssm CUDA kernels" if M.MambaCUDA else "pure-PyTorch selective scan")
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name()})" if dev.type == "cuda" else ""))

    rd = lambda n: [l.strip() for l in open(os.path.join(args.split_dir, f"subgroup_{n}.txt")) if l.strip()]
    split = {n: rd(n) for n in ("training", "validation", "testing")}
    if args.max_patients:
        split = {n: v[:max(2, args.max_patients // 3)] for n, v in split.items()}
    t0 = time.time()
    allrecs = load_sequences(args.data, sum(split.values(), []), None if args.max_patients else args.cache)
    by = {n: [r for r in allrecs if r["pid"] in set(v)] for n, v in split.items()}
    T = [r["x"].shape[0] for r in allrecs]
    print(f"loaded {len(allrecs)} sequences in {time.time() - t0:.0f}s; frames min/median/max "
          f"{min(T)}/{int(np.median(T))}/{max(T)}; sequences train/val/test "
          f"{len(by['training'])}/{len(by['validation'])}/{len(by['testing'])}")

    levels = tuple(int(l) for l in args.temporal_levels.split(",") if l.strip())
    model = TemporalMambaUNet(base=args.base, temporal_levels=levels, clock=args.clock == "phase").to(dev)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location="cpu"), strict=False)
        print(f"warm-started from {args.init}  (new params: {missing or 'none'}; ignored: {unexpected or 'none'})")
    nparams = sum(p.numel() for p in model.parameters())
    print(f"TM-UNet params: {nparams / 1e6:.2f}M  temporal levels {levels}  lam_temp {args.lam_temp}  "
          f"w_myo {args.w_myo} (tol {args.myo_tol})  clock {args.clock}")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train_time, best_val = train(model, by["training"], by["validation"], args, dev)
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")

    rows, trows, figrecs, ms = evaluate(model, by["testing"], dev)
    s_all = B.summarize(rows)
    s_gm = B.summarize(rows, lambda r: r["quality"] in ("Good", "Medium"))
    B.print_table("LV endocardium, official test split, ALL test patients", s_all)
    B.print_table("LV endocardium, official test split, GOOD+MEDIUM quality", s_gm)
    jp = np.nanmean([t["jitter_pred"] for t in trows]); vp = np.nanmean([t["viol_pred"] for t in trows])
    print(f"\n### Temporal consistency over all {sum(t['n_frames'] for t in trows)} test frames")
    print(f"  area jitter (mean |second difference|, % of mean area): pred {jp:.2f}", end="")
    if "jitter_ref" in trows[0]:
        print(f"   pseudo-ref {np.nanmean([t['jitter_ref'] for t in trows]):.2f}")
        print(f"  monotonicity violations (% of steps growing >2%): pred {vp:.2f}   pseudo-ref "
              f"{np.nanmean([t['viol_ref'] for t in trows]):.2f}")
        print(f"  Dice over all frames vs half_sequence_gt (pseudo-labels): "
              f"{np.nanmean([t['dice_all_frames_vs_pseudo'] for t in trows]):.4f}")
    else:
        print(f"\n  monotonicity violations: pred {vp:.2f}")
    eff = dict(params_M=nparams / 1e6, train_time_min=train_time / 60, inference_ms_per_frame=ms,
               peak_gpu_mem_GB=peak, best_val_dice=best_val)
    print(f"\n### Efficiency: {json.dumps({k: round(v, 3) for k, v in eff.items()})}")

    with open(os.path.join(args.out, "per_case.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "view", "phase", "quality"] + B.METRICS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    with open(os.path.join(args.out, "temporal.json"), "w") as f:
        json.dump(trows, f, default=float)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"all": s_all, "good_medium": s_gm, "efficiency": eff, "args": vars(args)}, f, indent=1)
    B.save_figure(figrecs, rows, os.path.join(args.out, "qualitative.png"))
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    print(f"\nsaved: {args.out}/summary.json, per_case.csv, temporal.json, qualitative.png, model.pt")


if __name__ == "__main__":
    main()
