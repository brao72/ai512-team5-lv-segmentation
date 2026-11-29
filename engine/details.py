"""Model sheet data: metrics from the run's per_case.csv, paired tests vs the baseline, efficiency."""
import csv
import json
import os

import numpy as np
from scipy.stats import wilcoxon

from inference import MODELS_DIR, count_params, list_model_ids, load_config

METRICS = ["Dice", "IoU", "HD95", "ASD", "HD", "Precision", "Recall", "F1",
           "Accuracy", "Sensitivity", "Specificity"]
MM = {"HD95", "ASD", "HD"}


def _rows(mid):
    p = os.path.join(MODELS_DIR, mid, "per_case.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for m in METRICS:
            r[m] = float(r[m]) if r.get(m) not in (None, "", "nan") else np.nan
    return {(r["pid"], r["view"], r["phase"]): r for r in rows}


def _json(mid, name):
    p = os.path.join(MODELS_DIR, mid, name)
    return json.load(open(p)) if os.path.exists(p) else None


def metric_table(mid, ref):
    rows, base = _rows(mid), _rows(ref) if ref and ref != mid else None
    if rows is None:
        return None
    out = {}
    for subset, keep in (("all", lambda r: True), ("good_medium", lambda r: r["quality"] in ("Good", "Medium"))):
        out[subset] = {}
        for ph in ("ED", "ES"):
            ks = sorted(k for k, r in rows.items() if r["phase"] == ph and keep(r))
            tab = {"n": len(ks), "metrics": []}
            for m in METRICS:
                v = np.array([rows[k][m] for k in ks])
                row = {"metric": m, "unit": "mm" if m in MM else "", "mean": float(np.nanmean(v)),
                       "std": float(np.nanstd(v)), "lower_is_better": m in MM}
                if base:
                    kk = [k for k in ks if k in base]
                    a = np.array([base[k][m] for k in kk])
                    b = np.array([rows[k][m] for k in kk])
                    ok = ~(np.isnan(a) | np.isnan(b))
                    row["ref_mean"] = float(np.nanmean(a))
                    if ok.sum() >= 5 and not np.allclose(a[ok], b[ok]):
                        row["p"] = float(wilcoxon(a[ok], b[ok]).pvalue)
                        better = (b[ok].mean() < a[ok].mean()) if m in MM else (b[ok].mean() > a[ok].mean())
                        row["direction"] = "better" if better else "worse"
                tab["metrics"].append(row)
            out[subset][ph] = tab
    return out


def temporal_summary(mid):
    t = _json(mid, "temporal.json")
    if not t:
        return None
    g = lambda k: [x[k] for x in t if x.get(k) is not None]
    s = dict(n_sequences=len(t), n_frames=int(sum(x["n_frames"] for x in t)),
             jitter_pct=float(np.mean(g("jitter_pred"))), growth_steps_pct=float(np.mean(g("viol_pred"))))
    if g("jitter_ref"):
        s.update(ref_jitter_pct=float(np.mean(g("jitter_ref"))), ref_growth_steps_pct=float(np.mean(g("viol_ref"))),
                 dice_all_frames=float(np.mean(g("dice_all_frames_vs_pseudo"))))
    return s


def model_card(mid):
    cfg = load_config(mid)
    summ = _json(mid, "summary.json") or {}
    eff = summ.get("efficiency", {})
    gm = (summ.get("good_medium") or {})
    dice = lambda ph: (gm.get(ph) or {}).get("Dice", [None])[0] if gm.get(ph) else None
    return dict(id=mid, name=cfg.get("name", mid), short=cfg.get("short", ""), role=cfg.get("role", ""), citation=cfg.get("citation", ""),
                kind=cfg["kind"], available=cfg["available"], has_results=bool(summ),
                params_m=eff.get("params_M") or ((count_params(mid) or 0) / 1e6 or None),
                dice_ed=dice("ED"), dice_es=dice("ES"),
                inference_ms=eff.get("inference_ms_per_image") or eff.get("inference_ms_per_frame"),
                input=("sequence" if cfg["kind"] == "temporal" else "image"), color=cfg.get("color"))


def model_detail(mid):
    cfg = load_config(mid)
    ref = cfg.get("reference", "unet")
    if ref not in list_model_ids() or ref == mid:
        ref = None
    summ = _json(mid, "summary.json") or {}
    files = [f for f in ("qualitative.png",) if os.path.exists(os.path.join(MODELS_DIR, mid, f))]
    card = model_card(mid)
    return dict(card, description=cfg.get("description", []), architecture=cfg.get("architecture", []),
                training=cfg.get("training", {}), notes=cfg.get("notes", []), reference=ref,
                reference_name=load_config(ref).get("name") if ref else None,
                efficiency=summ.get("efficiency"), metrics=metric_table(mid, ref),
                temporal=temporal_summary(mid), figures=files)
