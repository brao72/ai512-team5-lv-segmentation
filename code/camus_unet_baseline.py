#!/usr/bin/env python3
"""
CAMUS LV-endocardium segmentation -- U-Net baseline, single-fold quick run.

Usage:
    python camus_unet_baseline.py --data /path/to/database_nifti --fold 0 --epochs 60

Expected layout (CAMUS public release):
    <data>/patientXXXX/patientXXXX_{2CH,4CH}_{ED,ES}.nii.gz
    <data>/patientXXXX/patientXXXX_{2CH,4CH}_{ED,ES}_gt.nii.gz
    <data>/patientXXXX/Info_{2CH,4CH}.cfg            (optional: image quality, EF, volumes)
Labels: 0 background, 1 LV endocardium (cavity), 2 myocardium, 3 left atrium.

Protocol: patient-level 10-fold split (seeded), test = fold k, val = fold k+1, train = rest.
Training: 4-class segmentation at 256x256, CE + Dice loss.
Evaluation: logits upsampled to the NATIVE grid, argmax, LV = class 1, largest component +
hole filling, metrics in mm using the image spacing. Reported per phase (ED / ES) on all
test patients and on the good+medium-quality subset (the subset used for Table 1 of the paper).
"""
import argparse
import contextlib
import csv
import glob
import json
import os
import random
import time

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

VIEWS, PHASES = ["2CH", "4CH"], ["ED", "ES"]
SIZE = 256
NCLS = 4
METRICS = ["Dice", "IoU", "HD95", "ASD", "HD", "Precision", "Recall", "F1",
           "Accuracy", "Sensitivity", "Specificity"]
PAPER = {  # CAMUS paper, Table 1 (LVEndo, good+medium patients, 10-fold CV)
    "U-Net 1 (2M)": {"ED": (0.934, 1.7, 5.5), "ES": (0.905, 1.8, 5.7)},
    "U-Net 2 (18M)": {"ED": (0.939, 1.6, 5.3), "ES": (0.916, 1.6, 5.5)},
}


# ----------------------------------------------------------------------------- device / AMP
def amp_dtype(device):
    if device.type != "cuda":
        return None
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8  # Ampere/Ada+; T4/P100 lack it
    return torch.bfloat16 if native_bf16 else torch.float16


def amp(device):
    dt = amp_dtype(device)
    return torch.autocast("cuda", dtype=dt) if dt is not None else contextlib.nullcontext()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ----------------------------------------------------------------------------- data
def find_file(pdir, stem):
    for ext in (".nii.gz", ".nii", ".mhd"):
        p = os.path.join(pdir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def read_image(path):
    im = sitk.ReadImage(path)
    arr = np.squeeze(sitk.GetArrayFromImage(im))
    # SimpleITK spacing is (x, y[, z]); numpy array is (.., y, x) -> reverse, keep last 2
    spacing = tuple(float(s) for s in im.GetSpacing()[::-1])[-arr.ndim:]
    return arr, spacing


def parse_cfg(path):
    info = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    info[k.strip()] = v.strip()
    return info


def load_camus(root, max_patients=None):
    pdirs = sorted(d for d in glob.glob(os.path.join(root, "patient*")) if os.path.isdir(d))
    if not pdirs:
        raise SystemExit(f"No patient* folders found under {root}")
    if max_patients:
        pdirs = pdirs[:max_patients]
    recs = []
    for pdir in pdirs:
        pid = os.path.basename(pdir)
        for v in VIEWS:
            info = parse_cfg(os.path.join(pdir, f"Info_{v}.cfg"))
            for ph in PHASES:
                ip = find_file(pdir, f"{pid}_{v}_{ph}")
                gp = find_file(pdir, f"{pid}_{v}_{ph}_gt")
                if ip is None or gp is None:
                    continue
                img, sp = read_image(ip)
                gt, _ = read_image(gp)
                recs.append(dict(pid=pid, view=v, phase=ph, img=img, gt=gt.astype(np.uint8),
                                 spacing=sp, quality=info.get("ImageQuality", "?")))
    if not recs:
        raise SystemExit("Found patient folders but no <pid>_<view>_<phase>[_gt] images.")
    return recs


def make_split(pids, fold, k=10, seed=0):
    pids = sorted(set(pids))
    random.Random(seed).shuffle(pids)
    folds = [pids[i::k] for i in range(k)]
    test, val = set(folds[fold % k]), set(folds[(fold + 1) % k])
    return set(pids) - test - val, val, test


def normalize(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def to_tensors(recs):
    xs, ys = [], []
    for r in recs:
        x = torch.from_numpy(normalize(r["img"]))[None, None]
        y = torch.from_numpy(r["gt"]).float()[None, None]
        xs.append(F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0])
        ys.append(F.interpolate(y, size=(SIZE, SIZE), mode="nearest")[0, 0].long())
    return torch.stack(xs), torch.stack(ys)


def augment(x, y):
    """Light GPU augmentation: rotation +-10 deg, scale +-10%, shift +-5%, gamma. No flips
    (echo views have a fixed anatomical orientation)."""
    B, dev = x.shape[0], x.device
    u = lambda: torch.rand(B, device=dev) * 2 - 1
    ang, sc, tx, ty = u() * np.deg2rad(10), 1 + u() * 0.1, u() * 0.05, u() * 0.05
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()
    gamma = torch.exp(u().view(B, 1, 1, 1) * 0.3)
    return x.clamp(0, 1) ** gamma, y


# ----------------------------------------------------------------------------- model
def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Compact U-Net. base=16 -> ~1.9M params (close to 'U-Net 1' of the CAMUS paper)."""

    def __init__(self, cin=1, ncls=NCLS, base=16, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([conv_block(cin, ch[0])] +
                                 [conv_block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([conv_block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], ncls, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()  # bottleneck output is x itself
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


# ----------------------------------------------------------------------------- training
def dice_loss(logits, y):
    p = logits.softmax(1)
    oh = F.one_hot(y, NCLS).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (den + 1))[1:].mean()


@torch.no_grad()
def predict(model, X, bs=32):
    model.eval()
    outs = []
    for i in range(0, len(X), bs):
        with amp(X.device):
            outs.append(model(X[i:i + bs]).float())
    return torch.cat(outs)


def val_dice(model, X, Y):
    p, g = predict(model, X).argmax(1) == 1, Y == 1
    inter = (p & g).sum((1, 2)).float()
    s = (p.sum((1, 2)) + g.sum((1, 2))).float()
    return ((2 * inter + 1e-6) / (s + 1e-6)).mean().item()


def train(model, Xtr, Ytr, Xva, Yva, args):
    dev = Xtr.device
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype(dev) == torch.float16)
    steps = max(1, len(Xtr) // args.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps)
    best, best_state, t0 = -1.0, None, time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=Xtr.device)
        tot = 0.0
        for i in range(steps):
            idx = perm[i * args.bs:(i + 1) * args.bs]
            x, y = augment(Xtr[idx], Ytr[idx])
            with amp(dev):
                out = model(x)
            out = out.float()
            loss = F.cross_entropy(out, y) + dice_loss(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        vd = val_dice(model, Xva, Yva)
        if vd > best:
            best = vd
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1:3d}/{args.epochs}  loss {tot / steps:.4f}  val LV Dice {vd:.4f}  "
              f"best {best:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    model.load_state_dict(best_state)
    return time.time() - t0, best


# ----------------------------------------------------------------------------- evaluation
def postprocess(m):
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(m)


def surface(m):
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def lv_metrics(pred, gt, spacing):
    tp = np.sum(pred & gt); fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt); tn = np.sum(~pred & ~gt)
    e = 1e-8
    r = dict(Dice=2 * tp / (2 * tp + fp + fn + e), IoU=tp / (tp + fp + fn + e),
             Precision=tp / (tp + fp + e), Recall=tp / (tp + fn + e),
             Specificity=tn / (tn + fp + e), Accuracy=(tp + tn) / (tp + tn + fp + fn))
    r["F1"] = 2 * r["Precision"] * r["Recall"] / (r["Precision"] + r["Recall"] + e)
    r["Sensitivity"] = r["Recall"]
    if pred.any() and gt.any():
        s_p, s_g = surface(pred), surface(gt)
        d_pg = ndimage.distance_transform_edt(~s_g, sampling=spacing)[s_p]  # pred -> gt (mm)
        d_gp = ndimage.distance_transform_edt(~s_p, sampling=spacing)[s_g]  # gt -> pred (mm)
        r["HD"] = float(max(d_pg.max(), d_gp.max()))
        r["HD95"] = float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))
        r["ASD"] = float((d_pg.sum() + d_gp.sum()) / (len(d_pg) + len(d_gp)))  # symmetric
    else:
        r.update(HD=np.nan, HD95=np.nan, ASD=np.nan)
    return {k: float(v) for k, v in r.items()}


def evaluate(model, recs, X):
    logits = predict(model, X)
    rows = []
    for r, lg in zip(recs, logits):
        H, W = r["gt"].shape
        up = F.interpolate(lg[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        pred = postprocess(up.argmax(0).cpu().numpy() == 1)
        m = lv_metrics(pred, r["gt"] == 1, r["spacing"])
        m.update(pid=r["pid"], view=r["view"], phase=r["phase"], quality=r["quality"])
        r["pred"] = pred
        rows.append(m)
    return rows


@torch.no_grad()
def latency_ms(model, X, n=50):
    model.eval()
    n = min(n, len(X))
    for i in range(5):
        with amp(X.device):
            model(X[i % len(X)][None])
    sync(X.device)
    t0 = time.perf_counter()
    for i in range(n):
        with amp(X.device):
            model(X[i][None])
    sync(X.device)
    return (time.perf_counter() - t0) / n * 1000


def summarize(rows, keep=lambda r: True):
    out = {}
    for ph in PHASES:
        sel = [r for r in rows if r["phase"] == ph and keep(r)]
        out[ph] = {"n": len(sel)}
        for m in METRICS:
            v = np.array([r[m] for r in sel], dtype=float)
            out[ph][m] = (float(np.nanmean(v)), float(np.nanstd(v))) if len(v) else (np.nan, np.nan)
    return out


def print_table(title, summ):
    print(f"\n### {title}")
    print("| Metric | ED (n=%d) | ES (n=%d) |" % (summ["ED"]["n"], summ["ES"]["n"]))
    print("|---|---|---|")
    for m in METRICS:
        unit = " (mm)" if m in ("HD95", "ASD", "HD") else ""
        ed, es = summ["ED"][m], summ["ES"][m]
        fmt = "%.2f ± %.2f" if unit else "%.4f ± %.4f"
        print(f"| {m}{unit} | {fmt % ed} | {fmt % es} |")


def save_figure(recs, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(range(len(rows)), key=lambda i: rows[i]["Dice"])
    picks = order[-3:][::-1] + order[:3]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, i in zip(axes.flat, picks):
        r, m = recs[i], rows[i]
        ax.imshow(r["img"], cmap="gray", aspect=r["spacing"][0] / r["spacing"][1])
        ax.contour(r["gt"] == 1, levels=[0.5], colors="lime", linewidths=1.2)
        ax.contour(r["pred"], levels=[0.5], colors="red", linewidths=1.2)
        ax.set_title(f"{r['pid']} {r['view']} {r['phase']} ({r['quality']})\n"
                     f"Dice {m['Dice']:.3f}  HD {m['HD']:.1f} mm", fontsize=9)
        ax.axis("off")
    fig.suptitle("U-Net baseline - top: best 3, bottom: worst 3   (green = GT, red = prediction)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing patientXXXX/ subfolders")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16, help="U-Net base width (16 ~ 1.9M params)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_patients", type=int, default=None, help="debug: load only N patients")
    ap.add_argument("--split_dir", default=None, help="CAMUS database_split folder (official split)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"runs/unet_fold{args.fold}"
    os.makedirs(out, exist_ok=True)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name()})" if dev.type == "cuda" else ""))

    t0 = time.time()
    recs = load_camus(args.data, args.max_patients)
    pids = sorted({r["pid"] for r in recs})
    qual = {}
    for r in recs:
        qual[r["quality"]] = qual.get(r["quality"], 0) + 1
    print(f"loaded {len(recs)} annotated images from {len(pids)} patients in {time.time() - t0:.0f}s")
    print(f"image quality counts (images): {qual}")
    print(f"example native shape {recs[0]['img'].shape}, spacing (mm) {recs[0]['spacing']}")

    if args.split_dir:  # official CAMUS split: subgroup_{training,validation,testing}.txt
        rd = lambda n: {l.strip() for l in open(os.path.join(args.split_dir, f"subgroup_{n}.txt")) if l.strip()}
        tr, va, te = (rd(n) & set(pids) for n in ("training", "validation", "testing"))
        print("using official split from", args.split_dir)
    else:
        tr, va, te = make_split(pids, args.fold, seed=args.seed)
    assert not (tr & te) and not (va & te) and not (tr & va), "patient leakage!"
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump({"train": sorted(tr), "val": sorted(va), "test": sorted(te)}, f, indent=1)
    R = {k: [r for r in recs if r["pid"] in S] for k, S in (("train", tr), ("val", va), ("test", te))}
    print(f"split (patients): train {len(tr)}  val {len(va)}  test {len(te)}  -> images "
          f"{len(R['train'])}/{len(R['val'])}/{len(R['test'])}")

    Xtr, Ytr = (t.to(dev) for t in to_tensors(R["train"]))
    Xva, Yva = (t.to(dev) for t in to_tensors(R["val"]))
    Xte, _ = to_tensors(R["test"])
    Xte = Xte.to(dev)

    model = UNet(base=args.base).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"U-Net params: {nparams / 1e6:.2f}M")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train_time, best_val = train(model, Xtr, Ytr, Xva, Yva, args)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
    lat = latency_ms(model, Xte)

    rows = evaluate(model, R["test"], Xte)
    s_all = summarize(rows)
    s_gm = summarize(rows, lambda r: r["quality"] in ("Good", "Medium"))

    print_table(f"LV endocardium, test fold {args.fold}, ALL test patients", s_all)
    print_table(f"LV endocardium, test fold {args.fold}, GOOD+MEDIUM quality", s_gm)
    print("\n### Paper reference (Table 1, good+medium, 10-fold): Dice / dm(mm) / dH(mm)")
    for k, v in PAPER.items():
        print(f"  {k}: ED {v['ED']}  ES {v['ES']}")
    print("  note: the paper's dm is the mean absolute distance -> compare with ASD; dH -> HD")
    eff = dict(params_M=nparams / 1e6, train_time_min=train_time / 60,
               inference_ms_per_image=lat, peak_gpu_mem_GB=peak_gb, best_val_dice=best_val)
    print(f"\n### Efficiency: {json.dumps({k: round(v, 3) for k, v in eff.items()})}")

    with open(os.path.join(out, "per_case.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "view", "phase", "quality"] + METRICS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"all": s_all, "good_medium": s_gm, "efficiency": eff, "args": vars(args)}, f, indent=1)
    save_figure(R["test"], rows, os.path.join(out, "qualitative.png"))
    torch.save(model.state_dict(), os.path.join(out, "unet.pt"))
    print(f"\nsaved: {out}/summary.json, per_case.csv, qualitative.png, unet.pt")


if __name__ == "__main__":
    main()
