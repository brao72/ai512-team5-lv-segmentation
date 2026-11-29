#!/usr/bin/env python3
"""
Add-on evaluation for the CAMUS U-Net baseline (uses a trained unet.pt, no retraining):

  1. Clinical indices: EDV, ESV, EF with the OFFICIAL CAMUS Simpson's biplane code
     (copied from CAMUS_public/jupyter/script_camus_ef.ipynb). Reference = same code on the
     expert GT masks. Reports corr, bias +- std, MAE, as in Table 2 of the CAMUS paper.
  2. Temporal consistency on the ED->ES half-sequences: per-frame Dice vs half_sequence_gt,
     LV-area curve smoothness (2nd difference) and monotonicity violations, pred vs GT.

Usage (same folder as camus_unet_baseline.py):
    python camus_eval_plus.py --data CAMUS_public/database_nifti \
        --split_dir CAMUS_public/database_split --weights runs/unet_official/unet.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F
from PIL.Image import Resampling
from skimage.measure import find_contours

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camus_unet_baseline as B  # noqa: E402


# ============================================================ official CAMUS Simpson's code
def resize_image(image, size, resample=Resampling.NEAREST):
    return np.array(PIL.Image.fromarray(image).resize(size, resample=resample))


def resize_image_to_isotropic(image, spacing, resample=Resampling.NEAREST):
    scaling = np.array(spacing) / min(spacing)
    new_height, new_width = (np.array(image.shape) * scaling).round().astype(int)
    return resize_image(image, (new_width, new_height), resample=resample), min(spacing)


def _find_distance_to_edge(segmentation, point_on_mid_line, normal_direction):
    distance = 8
    while True:
        y, x = np.round(point_on_mid_line + distance * normal_direction).astype(int)
        if segmentation.shape[0] <= y or y < 0 or segmentation.shape[1] <= x or x < 0:
            return distance
        elif segmentation[y, x] == 0:
            return distance
        distance += 0.5


def _distance_line_to_points(p0, p1, points):
    d = p1 - p0
    v = p0 - points
    cross = d[0] * v[:, 1] - d[1] * v[:, 0]  # 2D cross product (np.cross on 2D is deprecated)
    return np.absolute(cross) / np.linalg.norm(d)


def _get_angle_of_lines_to_point(reference_point, moving_points):
    diff = moving_points - reference_point
    return abs(np.degrees(np.arctan2(diff[:, 0], diff[:, 1])))


def _compute_diameters(segmentation, voxelspacing):
    segmentation, isotropic_spacing = resize_image_to_isotropic(segmentation, voxelspacing)
    contour = find_contours(segmentation, 0.5)[0]
    best_length = 0
    for point_idx in range(2, len(contour)):
        previous_points = contour[:point_idx]
        angles = _get_angle_of_lines_to_point(contour[point_idx], previous_points)
        for acute_angle_idx in np.nonzero(angles <= 45)[0]:
            inter = contour[acute_angle_idx + 1:point_idx]
            if np.all(_distance_line_to_points(contour[point_idx], contour[acute_angle_idx], inter) <= 8):
                distance = np.linalg.norm(contour[point_idx] - contour[acute_angle_idx])
                if best_length < distance:
                    best_length, best_i, best_j = distance, point_idx, acute_angle_idx
    mid_point = int(best_j + round((best_i - best_j) / 2))
    mid_line_length, apex = 0, 0
    for i in range(len(contour)):
        length = np.linalg.norm(contour[mid_point] - contour[i])
        if mid_line_length < length:
            mid_line_length, apex = length, i
    direction = contour[apex] - contour[mid_point]
    normal = np.array([-direction[1], direction[0]])
    normal = normal / np.linalg.norm(normal)
    diameters = []
    for fraction in np.linspace(0, 1, 20, endpoint=False):
        p = contour[mid_point] + direction * fraction
        diameters.append((_find_distance_to_edge(segmentation, p, normal) +
                          _find_distance_to_edge(segmentation, p, -normal)) * isotropic_spacing)
    return np.array(diameters), (mid_line_length * isotropic_spacing) / 20


def _volume(a2c_d, a4c_d, step):
    return round(np.sum((a2c_d / 1000) * (a4c_d / 1000)) * (step / 1000) * np.pi / 4 * 1e6)


def compute_left_ventricle_volumes(a2c_ed, a2c_es, a2c_sp, a4c_ed, a4c_es, a4c_sp):
    d = [_compute_diameters(m.astype(np.uint8), s) for m, s in
         ((a2c_ed, a2c_sp), (a2c_es, a2c_sp), (a4c_ed, a4c_sp), (a4c_es, a4c_sp))]
    step = max(x[1] for x in d)
    return _volume(d[0][0], d[2][0], step), _volume(d[1][0], d[3][0], step)


def edv_esv_ef(masks, spacings):
    """masks[(view, phase)] -> binary LV mask; returns (EDV, ESV, EF) or NaNs if Simpson fails."""
    try:
        edv, esv = compute_left_ventricle_volumes(
            masks[("2CH", "ED")], masks[("2CH", "ES")], spacings["2CH"],
            masks[("4CH", "ED")], masks[("4CH", "ES")], spacings["4CH"])
        return float(edv), float(esv), 100.0 * (edv - esv) / edv
    except Exception:
        return np.nan, np.nan, np.nan


# ============================================================ helpers
def prep(img):
    x = torch.from_numpy(B.normalize(img))[None, None]
    return F.interpolate(x, size=(B.SIZE, B.SIZE), mode="bilinear", align_corners=False)[0]


@torch.no_grad()
def predict_lv(model, imgs, dev, bs=32):
    """imgs: list of 2D native-resolution arrays -> list of binary LV masks at native resolution."""
    X = torch.stack([prep(i) for i in imgs]).to(dev)
    logits = B.predict(model, X, bs)
    out = []
    for lg, im in zip(logits, imgs):
        up = F.interpolate(lg[None], size=im.shape, mode="bilinear", align_corners=False)[0]
        out.append(B.postprocess(up.argmax(0).cpu().numpy() == 1))
    return out


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * np.sum(a & b) / s if s else 1.0


def agreement(pred, ref):
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    ok = ~(np.isnan(p) | np.isnan(r))
    p, r = p[ok], r[ok]
    if len(p) < 3:
        return dict(n=int(len(p)))
    d = p - r
    return dict(n=int(len(p)), corr=float(np.corrcoef(p, r)[0, 1]), bias=float(d.mean()),
                std=float(d.std()), mae=float(np.abs(d).mean()))


def area_curve_stats(areas):
    a = np.asarray(areas, float)
    m = a.mean() + 1e-8
    jitter = float(np.mean(np.abs(np.diff(a, 2))) / m * 100) if len(a) > 2 else np.nan   # % of mean area
    viol = float(np.mean(np.diff(a) > 0.02 * m) * 100) if len(a) > 1 else np.nan       # % of steps that grow >2%
    return jitter, viol


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--weights", default="runs/unet_official/unet.pt")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--subset", default="testing", choices=["testing", "validation", "training"])
    ap.add_argument("--max_patients", type=int, default=None)
    ap.add_argument("--out", default="runs/eval_plus")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    model = B.UNet(base=args.base).to(dev)
    model.load_state_dict(torch.load(args.weights, map_location=dev))
    model.eval()
    print(f"device {dev}; loaded {args.weights}")

    pids = sorted(l.strip() for l in open(os.path.join(args.split_dir, f"subgroup_{args.subset}.txt")) if l.strip())
    if args.max_patients:
        pids = pids[:args.max_patients]

    clin, temporal = [], []
    for k, pid in enumerate(pids):
        pdir = os.path.join(args.data, pid)
        info = {v: B.parse_cfg(os.path.join(pdir, f"Info_{v}.cfg")) for v in B.VIEWS}
        gt_m, pr_m, sp = {}, {}, {}
        for v in B.VIEWS:
            imgs = []
            for ph in B.PHASES:
                img, s = B.read_image(B.find_file(pdir, f"{pid}_{v}_{ph}"))
                gt, _ = B.read_image(B.find_file(pdir, f"{pid}_{v}_{ph}_gt"))
                sp[v] = s[-2:]
                gt_m[(v, ph)] = gt == 1
                imgs.append(img)
            for ph, m in zip(B.PHASES, predict_lv(model, imgs, dev)):
                pr_m[(v, ph)] = m

            # ---- temporal: half sequence ED -> ES
            sq, gq = B.find_file(pdir, f"{pid}_{v}_half_sequence"), B.find_file(pdir, f"{pid}_{v}_half_sequence_gt")
            if sq and gq:
                seq, s3 = B.read_image(sq)
                gseq, _ = B.read_image(gq)
                px = float(np.prod(s3[-2:]))  # mm^2 per pixel
                preds = predict_lv(model, list(seq), dev)
                pa = [p.sum() * px for p in preds]
                ga = [(g == 1).sum() * px for g in gseq]
                pj, pv = area_curve_stats(pa)
                gj, gv = area_curve_stats(ga)
                temporal.append(dict(pid=pid, view=v, quality=info[v].get("ImageQuality", "?"), n_frames=len(seq),
                                     dice_all_frames=float(np.mean([dice(p, g == 1) for p, g in zip(preds, gseq)])),
                                     jitter_pred=pj, jitter_gt=gj, viol_pred=pv, viol_gt=gv,
                                     area_pred=[float(a) for a in pa], area_gt=[float(a) for a in ga]))

        g = edv_esv_ef(gt_m, sp)
        p = edv_esv_ef(pr_m, sp)
        q = [info[v].get("ImageQuality", "?") for v in B.VIEWS]
        ref_ef = float(info["4CH"].get("EF", info["2CH"].get("EF", "nan")))
        clin.append(dict(pid=pid, gm=all(x in ("Good", "Medium") for x in q),
                         edv_gt=g[0], esv_gt=g[1], ef_gt=g[2], edv_pred=p[0], esv_pred=p[1], ef_pred=p[2],
                         ef_ref=ref_ef))
        print(f"[{k + 1}/{len(pids)}] {pid}  EF ref {ref_ef:.0f} | GT-mask {g[2]:.1f} | pred {p[2]:.1f}", flush=True)

    # ---------------------------------------------------------------- clinical report
    def clin_table(rows, title):
        print(f"\n### Clinical indices — {title} (n={len(rows)} patients)")
        print("| Index | corr | bias ± std | MAE |\n|---|---|---|---|")
        res = {}
        for name, a, b, unit in (("EDV", "edv_pred", "edv_gt", "ml"), ("ESV", "esv_pred", "esv_gt", "ml"),
                                 ("EF", "ef_pred", "ef_gt", "%"),
                                 ("EF vs Info.cfg EF", "ef_pred", "ef_ref", "%"),
                                 ("(sanity) GT-mask EF vs Info.cfg EF", "ef_gt", "ef_ref", "%")):
            r = agreement([x[a] for x in rows], [x[b] for x in rows])
            res[name] = r
            if "corr" in r:
                print(f"| {name} | {r['corr']:.3f} | {r['bias']:+.1f} ± {r['std']:.1f} {unit} | {r['mae']:.1f} {unit} |")
        fails = sum(np.isnan(x["ef_pred"]) for x in rows)
        print(f"Simpson failures on predicted masks: {fails}/{len(rows)}")
        return res

    res_all = clin_table(clin, "ALL test patients")
    res_gm = clin_table([r for r in clin if r["gm"]], "GOOD+MEDIUM patients")
    print("\n### Paper reference (Table 2 of the project PDF): corr / MAE")
    print("  U-Net 1:        EDV 0.947 / 10.9 ml   ESV 0.955 / 8.2 ml   EF 0.791 / 5.6 %")
    print("  U-Net 2:        EDV 0.954 /  9.8 ml   ESV 0.964 / 6.8 ml   EF 0.823 / 5.3 %")
    print("  Intra-observer: EDV 0.978 /  6.2 ml   ESV 0.981 / 4.5 ml   EF 0.896 / 0.9 %")

    # ---------------------------------------------------------------- temporal report
    if temporal:
        T = lambda key, rows: (np.nanmean([r[key] for r in rows]), np.nanstd([r[key] for r in rows]))
        print(f"\n### Temporal consistency on ED→ES half-sequences (n={len(temporal)} sequences)")
        print("| Metric | Prediction | Ground truth |\n|---|---|---|")
        print("| Dice over ALL frames | %.4f ± %.4f | — |" % T("dice_all_frames", temporal))
        print("| Area jitter, mean |Δ²area| (%% of mean area) | %.2f ± %.2f | %.2f ± %.2f |" %
              (*T("jitter_pred", temporal), *T("jitter_gt", temporal)))
        print("| Monotonicity violations (%% of steps with >2%% growth) | %.2f ± %.2f | %.2f ± %.2f |" %
              (*T("viol_pred", temporal), *T("viol_gt", temporal)))
        save_temporal_fig(temporal, os.path.join(args.out, "temporal_area_curves.png"))

    save_ef_fig(clin, os.path.join(args.out, "ef_scatter.png"))
    with open(os.path.join(args.out, "eval_plus.json"), "w") as f:
        json.dump(dict(clinical_all=res_all, clinical_good_medium=res_gm, clinical_rows=clin,
                       temporal=temporal), f, indent=1, default=float)
    print(f"\nsaved: {args.out}/eval_plus.json, ef_scatter.png, temporal_area_curves.png")


def save_ef_fig(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (k, unit) in zip(axes, (("edv", "ml"), ("esv", "ml"), ("ef", "%"))):
        g = np.array([r[f"{k}_gt"] for r in rows], float)
        p = np.array([r[f"{k}_pred"] for r in rows], float)
        gm = np.array([r["gm"] for r in rows])
        ok = ~(np.isnan(g) | np.isnan(p))
        ax.scatter(g[ok & gm], p[ok & gm], s=18, label="good/medium")
        ax.scatter(g[ok & ~gm], p[ok & ~gm], s=18, marker="x", label="poor")
        lo, hi = np.nanmin([g[ok].min(), p[ok].min()]), np.nanmax([g[ok].max(), p[ok].max()])
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        r = np.corrcoef(g[ok], p[ok])[0, 1]
        ax.set_title(f"{k.upper()}  (r = {r:.3f}, MAE = {np.abs(p[ok] - g[ok]).mean():.1f} {unit})")
        ax.set_xlabel(f"from expert masks ({unit})")
        ax.set_ylabel(f"from U-Net masks ({unit})")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_temporal_fig(temporal, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    worst = sorted(temporal, key=lambda r: -r["jitter_pred"])[:3]
    best = sorted(temporal, key=lambda r: r["jitter_pred"])[:3]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, r in zip(axes.flat, worst + best):
        t = np.arange(r["n_frames"])
        ax.plot(t, np.array(r["area_gt"]) / 100, "g-o", ms=3, label="ground truth")
        ax.plot(t, np.array(r["area_pred"]) / 100, "r-o", ms=3, label="U-Net (frame by frame)")
        ax.set_title(f"{r['pid']} {r['view']} ({r['quality']})  jitter {r['jitter_pred']:.1f}% "
                     f"vs GT {r['jitter_gt']:.1f}%", fontsize=9)
        ax.set_xlabel("frame (ED → ES)")
        ax.set_ylabel("LV area (cm²)")
        ax.legend(fontsize=7)
    fig.suptitle("LV area over the ED→ES half-sequence — top: least smooth predictions, bottom: smoothest")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
