#!/usr/bin/env python3
"""
Figures comparing CAMUS runs (reads each run's per_case.csv + summary.json).

Usage:
    python plot_runs.py runs/unet_ws:U-Net runs/mamba_official:Hybrid-Mamba [dir:Name ...] \
        --subset all|gm --outdir figures
The FIRST run is the reference. Produces:
    fig_paired_improvement_<subset>.png  mean per-image improvement vs reference, 95% bootstrap CI
    fig_per_image_dice_<subset>.png      per-image Dice, reference vs each model (ED, ES)
    fig_efficiency.png                   params / training time / inference / GPU memory
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

# reference palette (light mode): categorical slots in fixed order, ink + surface tokens
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
LOWER_BETTER = {"HD95", "ASD", "HD"}
PANEL_METRICS = [("Dice", ""), ("ASD", " (mm)"), ("HD95", " (mm)"), ("HD", " (mm)"),
                 ("Precision", ""), ("Recall", "")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": INK,
})


def load(run):
    rows = list(csv.DictReader(open(os.path.join(run, "per_case.csv"))))
    for r in rows:
        for k, v in r.items():
            if k not in ("pid", "view", "phase", "quality"):
                r[k] = float(v) if v not in ("", "nan") else np.nan
    eff = json.load(open(os.path.join(run, "summary.json"))).get("efficiency", {})
    return {(r["pid"], r["view"], r["phase"]): r for r in rows}, eff


def boot_ci(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (n, len(d)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def paired(ref, other, metric, phase, keep):
    ks = sorted(k for k in ref if k[2] == phase and k in other and keep(ref[k]))
    a = np.array([ref[k][metric] for k in ks])
    b = np.array([other[k][metric] for k in ks])
    ok = ~(np.isnan(a) | np.isnan(b))
    return a[ok], b[ok]


def fig_improvement(data, names, keep, subset_label, path):
    ref = names[0]
    others = names[1:]
    fig, axes = plt.subplots(2, 3, figsize=(12, 3.0 + 1.1 * 2 * len(names[1:])))
    for ax, (m, unit) in zip(axes.flat, PANEL_METRICS):
        ylabels, y = [], 0
        for ph in ("ED", "ES"):
            for j, n in enumerate(others):
                a, b = paired(data[ref][0], data[n][0], m, ph, keep)
                d = (a - b) if m in LOWER_BETTER else (b - a)       # positive = better than reference
                lo, hi = boot_ci(d)
                p = wilcoxon(a, b).pvalue if not np.allclose(a, b) else 1.0
                c = SERIES[(names.index(n)) % len(SERIES)]
                ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(d.mean(), y, "o" if ph == "ED" else "s", ms=8, color=c,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
                ptxt = "p<0.001" if p < 0.001 else f"p={p:.3f}"
                ax.text(0.995, y, ptxt + (" *" if p < 0.05 else ""), transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=8.5,
                            color=INK if p < 0.05 else INK2, fontweight="bold" if p < 0.05 else "normal")
                ylabels.append(f"{ph} · {n}" if len(others) > 1 else ph)
                y += 1
            y += 0.4
        ax.axvline(0, color=INK2, lw=1, zorder=1)
        ticks = [i + (0.4 * (i // len(others))) for i in range(len(ylabels))]
        ax.set_yticks(ticks, ylabels)
        ax.set_ylim(-0.6, ticks[-1] + 0.6)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{m}{unit}")
        lo_x, hi_x = ax.get_xlim()
        span = max(abs(lo_x), abs(hi_x))
        ax.set_xlim(-span, span * 2.0)                                # right third = p-value column
        ticks = matplotlib.ticker.MaxNLocator(nbins=4).tick_values(-span, span)
        ax.set_xticks([t for t in ticks if -span <= t <= span])
    word = "better" if len(others) == 1 else "better than " + ref
    fig.suptitle(f"Per-image improvement over {ref}  ({subset_label})", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.905, f"Mean paired difference with 95% bootstrap CI · right of 0 = {others[0] if len(others) == 1 else 'model'} "
             f"{word} · p = paired Wilcoxon, * < 0.05 · ● ED  ■ ES", ha="left", color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_per_image(data, names, keep, subset_label, path):
    ref = names[0]
    others = names[1:]
    fig, axes = plt.subplots(len(others), 2, figsize=(10, 4.8 * len(others)), squeeze=False)
    for i, n in enumerate(others):
        c = SERIES[names.index(n) % len(SERIES)]
        for ax, ph in zip(axes[i], ("ED", "ES")):
            a, b = paired(data[ref][0], data[n][0], "Dice", ph, keep)
            ks = sorted(k for k in data[ref][0] if k[2] == ph and k in data[n][0] and keep(data[ref][0][k]))
            poor = np.array([data[ref][0][k]["quality"] == "Poor" for k in ks])
            lo = min(a.min(), b.min()) - 0.01
            ax.plot([lo, 1], [lo, 1], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.scatter(a[~poor], b[~poor], s=36, color=c, edgecolor=SURFACE, linewidth=1, zorder=2,
                       label="good / medium quality")
            if poor.any():
                ax.scatter(a[poor], b[poor], s=40, facecolor=SURFACE, edgecolor=c, linewidth=1.6, zorder=3,
                           label="poor quality")
            win = (b > a).mean()
            ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
            ax.set_aspect("equal")
            ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.set_xlabel(f"{ref} Dice"); ax.set_ylabel(f"{n} Dice")
            ax.set_title(f"{ph}  (n={len(a)})")
            ax.text(0.97, 0.03, f"above the dashed line = {n} better\n{n} better on {win:.0%} of images",
                    transform=ax.transAxes, va="bottom", ha="right", fontsize=9, color=INK2)
            if poor.any():
                ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle(f"Per-image LV Dice  ({subset_label})", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_efficiency(data, names, path, note=None):
    spec = [("Parameters", "M", ["params_M"], "{:.2f}"),
            ("Training time", "min", ["train_time_min"], "{:.1f}"),
            ("Inference", "ms / image", ["inference_ms_per_image", "inference_ms_per_frame"], "{:.1f}"),
            ("Peak GPU memory", "GB", ["peak_gpu_mem_GB"], "{:.1f}")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.9 + 0.55 * len(names) + 1.2))
    for ax, (title, unit, ks, f) in zip(axes, spec):
        vals = [next((data[n][1][k] for k in ks if k in data[n][1]), np.nan) for n in names]
        ys = np.arange(len(names))
        ax.barh(ys, vals, height=0.55, color=[SERIES[i % len(SERIES)] for i in range(len(names))], zorder=2)
        vmax = np.nanmax(vals)
        for yv, v in zip(ys, vals):
            if not np.isnan(v):
                ax.text(v + vmax * 0.02, yv, f.format(v), va="center", fontsize=9.5, color=INK)
        ax.set_yticks(ys, names)
        ax.invert_yaxis()
        ax.set_xlim(0, vmax * 1.3)
        ax.set_title(f"{title} ({unit})")
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle("Efficiency (same GPU)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    if note:
        fig.text(0.01, 0.01, note, ha="left", va="bottom", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.07 if note else 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--subset", choices=["all", "gm"], default="all")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--note", default=None, help="footnote for the efficiency figure")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    runs = [(r.split(":", 1) + [os.path.basename(r.rstrip("/"))])[:2] for r in args.runs]
    data = {n: load(d) for d, n in runs}
    names = [n for _, n in runs]
    keep = (lambda r: True) if args.subset == "all" else (lambda r: r["quality"] in ("Good", "Medium"))
    label = "all test images" if args.subset == "all" else "good + medium quality"
    p1 = os.path.join(args.outdir, f"fig_paired_improvement_{args.subset}.png")
    p2 = os.path.join(args.outdir, f"fig_per_image_dice_{args.subset}.png")
    p3 = os.path.join(args.outdir, "fig_efficiency.png")
    fig_improvement(data, names, keep, label, p1)
    fig_per_image(data, names, keep, label, p2)
    fig_efficiency(data, names, p3, args.note)
    print("saved:", p1, p2, p3, sep="\n  ")


if __name__ == "__main__":
    main()
