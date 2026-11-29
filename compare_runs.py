#!/usr/bin/env python3
"""
Side-by-side comparison of CAMUS runs (all metrics, ED/ES, mean ± std, paired Wilcoxon p-values
vs the FIRST run, plus efficiency).

Usage:
    python compare_runs.py runs/unet_ws:U-Net runs/mamba_official:Hybrid-Mamba [more_dir:Name ...]
Optional: --md comparison.md   (also save the tables as a Markdown file)
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import wilcoxon

METRICS = ["Dice", "IoU", "HD95", "ASD", "HD", "Precision", "Recall", "F1",
           "Accuracy", "Sensitivity", "Specificity"]
MM = {"HD95", "ASD", "HD"}
LOWER_BETTER = MM


def load(run):
    rows = list(csv.DictReader(open(os.path.join(run, "per_case.csv"))))
    for r in rows:
        for m in METRICS:
            r[m] = float(r[m]) if r[m] not in ("", "nan") else np.nan
    summ = json.load(open(os.path.join(run, "summary.json")))
    return rows, summ.get("efficiency", {})


def key(r):
    return (r["pid"], r["view"], r["phase"])


def fmt(v, m):
    mu, sd = np.nanmean(v), np.nanstd(v)
    return f"{mu:.2f} ± {sd:.2f}" if m in MM else f"{mu:.4f} ± {sd:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="dir:Name pairs; the first is the reference for p-values")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    runs = [(r.split(":", 1) + [os.path.basename(r.rstrip("/"))])[:2] for r in args.runs]
    data = {name: load(d) for d, name in runs}
    names = [n for _, n in runs]
    ref = names[0]
    out = []
    p = lambda s="": (print(s), out.append(s))

    common = set.intersection(*[{key(r) for r in data[n][0]} for n in names])
    p(f"Paired test images: {len(common)} (same patients/views/phases in every run)")
    for subset, keep in (("ALL test images", lambda r: True),
                         ("GOOD+MEDIUM quality", lambda r: r["quality"] in ("Good", "Medium"))):
        for ph in ("ED", "ES"):
            sel = {n: {key(r): r for r in data[n][0] if r["phase"] == ph and keep(r) and key(r) in common}
                   for n in names}
            ks = sorted(sel[ref])
            p(f"\n### {subset}, {ph} (n={len(ks)})")
            hdr = "| Metric | " + " | ".join(names) + " | " + " | ".join(f"p ({n} vs {ref})" for n in names[1:]) + " |"
            p(hdr)
            p("|" + "---|" * (1 + len(names) + len(names) - 1))
            for m in METRICS:
                vals = {n: np.array([sel[n][k][m] for k in ks]) for n in names}
                cells = [fmt(vals[n], m) for n in names]
                pv = []
                for n in names[1:]:
                    a, b = vals[ref], vals[n]
                    ok = ~(np.isnan(a) | np.isnan(b))
                    if ok.sum() < 5 or np.allclose(a[ok], b[ok]):
                        pv.append("—")
                        continue
                    pval = wilcoxon(a[ok], b[ok]).pvalue
                    better = (np.nanmean(b) < np.nanmean(a)) if m in LOWER_BETTER else (np.nanmean(b) > np.nanmean(a))
                    pv.append(f"{pval:.3f}{' *' if pval < 0.05 else ''} ({'better' if better else 'worse'})")
                unit = " (mm)" if m in MM else ""
                p(f"| {m}{unit} | " + " | ".join(cells) + " | " + " | ".join(pv) + " |")

    p("\n### Efficiency (same GPU only if the runs were trained on the same machine)")
    p("| | " + " | ".join(names) + " |")
    p("|" + "---|" * (1 + len(names)))
    rowsdef = [("Params (M)", ["params_M"], "{:.2f}"),
               ("Training time (min)", ["train_time_min"], "{:.1f}"),
               ("Inference (ms per image/frame)", ["inference_ms_per_image", "inference_ms_per_frame"], "{:.1f}"),
               ("Peak GPU memory (GB)", ["peak_gpu_mem_GB"], "{:.2f}"),
               ("Best val LV Dice", ["best_val_dice"], "{:.4f}")]
    for label, ks, f in rowsdef:
        cells = []
        for n in names:
            e = data[n][1]
            v = next((e[k] for k in ks if k in e), None)
            cells.append(f.format(v) if isinstance(v, (int, float)) else "—")
        p(f"| {label} | " + " | ".join(cells) + " |")
    p("\n* = significant at p < 0.05 (paired Wilcoxon signed-rank, per image). "
      "Lower is better for HD95/ASD/HD; higher for the rest.")
    if args.md:
        open(args.md, "w").write("\n".join(out) + "\n")
        print(f"\nsaved {args.md}")


if __name__ == "__main__":
    main()
