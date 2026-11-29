"""
EchoSeg inference: loads trained CAMUS models (U-Net, hybrid spatial Mamba, temporal Mamba, ...)
and runs them on NIfTI / PNG / JPG inputs with exactly the training-time pre- and post-processing.
"""
import base64
import io
import json
import os
import sys
import threading
import time

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.measure import find_contours

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import camus_unet_baseline as B  # noqa: E402
import camus_mamba as M  # noqa: E402
import camus_temporal as T  # noqa: E402

try:
    import camus_eval_plus as EP  # official CAMUS Simpson's biplane code
except Exception:  # pragma: no cover
    EP = None

MODELS_DIR = os.environ.get("ECHOSEG_MODELS", os.path.join(ROOT, "models"))
EXAMPLES_DIR = os.path.join(ROOT, "examples")
SINGLE_FRAME_KINDS = {"unet", "hybrid"}


def pick_device():
    if os.environ.get("ECHOSEG_DEVICE"):
        return torch.device(os.environ["ECHOSEG_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()


# ----------------------------------------------------------------------------- registry
def list_model_ids():
    if not os.path.isdir(MODELS_DIR):
        return []
    ids = [d for d in os.listdir(MODELS_DIR) if os.path.isfile(os.path.join(MODELS_DIR, d, "config.json"))]
    return sorted(ids, key=lambda i: (load_config(i).get("order", 99), i))


def load_config(mid):
    with open(os.path.join(MODELS_DIR, mid, "config.json")) as f:
        cfg = json.load(f)
    cfg["id"] = mid
    w = os.path.join(MODELS_DIR, mid, cfg.get("weights", "model.pt"))
    cfg["available"] = os.path.isfile(w)
    return cfg


def build_model(cfg):
    kind, base = cfg["kind"], cfg.get("base", 16)
    if kind == "unet":
        return B.UNet(base=base)
    if kind == "hybrid":
        return M.HybridMambaUNet(base=base)
    if kind == "temporal":
        kw = {}
        if "temporal_options" in cfg and hasattr(T.TemporalMambaUNet, "__init__"):
            kw = cfg["temporal_options"]
        return T.TemporalMambaUNet(base=base, temporal_levels=tuple(cfg.get("temporal_levels", (3, 4))), **kw)
    raise ValueError(f"unknown model kind {kind!r}")


_cache, _lock = {}, threading.Lock()


def get_model(mid):
    with _lock:
        if mid not in _cache:
            cfg = load_config(mid)
            if not cfg["available"]:
                raise FileNotFoundError(f"weights for '{mid}' not found in models/{mid}/")
            model = build_model(cfg)
            sd = torch.load(os.path.join(MODELS_DIR, mid, cfg.get("weights", "model.pt")), map_location="cpu")
            model.load_state_dict(sd)
            model.to(DEVICE).eval()
            _cache[mid] = (cfg, model)
        return _cache[mid]


def count_params(mid):
    cfg = load_config(mid)
    try:
        return sum(p.numel() for p in build_model(cfg).parameters())
    except Exception:
        return None


# ----------------------------------------------------------------------------- inputs
def read_upload(name, data):
    """Returns (frames: list of 2D arrays, spacing (row, col) in mm or None)."""
    low = name.lower()
    if low.endswith(".nii") or low.endswith(".nii.gz") or low.endswith(".mhd"):
        suffix = ".nii.gz" if low.endswith(".gz") else os.path.splitext(low)[1]
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            path = tmp.name
        try:
            im = sitk.ReadImage(path)
        finally:
            os.unlink(path)
        arr = np.squeeze(sitk.GetArrayFromImage(im))
        sp = tuple(float(s) for s in im.GetSpacing()[::-1])
        spacing = sp[-2:] if len(sp) >= 2 else None
        if arr.ndim == 2:
            return [arr], spacing
        if arr.ndim == 3:
            return list(arr), spacing
        raise ValueError(f"{name}: expected a 2D image or a 2D+time sequence, got shape {arr.shape}")
    try:
        img = Image.open(io.BytesIO(data))
    except Exception as e:
        raise ValueError(f"{name}: not a readable image. Use .nii / .nii.gz (CAMUS), .png, .jpg, .gif or .tif")
    frames = []
    try:
        while True:                                  # multi-frame GIF / TIFF -> sequence
            frames.append(np.array(img.convert("L")))
            img.seek(img.tell() + 1)
    except EOFError:
        pass
    return frames, None


def gt_to_lv(arr):
    """Ground-truth mask -> binary LV. CAMUS labels: 1 = LV cavity. Plain binary masks are accepted too."""
    u = np.unique(arr)
    if set(u.tolist()) <= {0, 1, 2, 3}:
        return arr == 1
    return arr > (arr.max() / 2)


# ----------------------------------------------------------------------------- model execution
def _prep_frame(img):
    x = torch.from_numpy(B.normalize(img))[None, None]
    return F.interpolate(x, size=(B.SIZE, B.SIZE), mode="bilinear", align_corners=False)[0]


def _prep_sequence(frames):
    seq = np.stack(frames)
    x = torch.from_numpy(B.normalize(seq))[:, None]                  # same per-sequence normalisation as training
    return F.interpolate(x, size=(B.SIZE, B.SIZE), mode="bilinear", align_corners=False)


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def run(mid, frames):
    """frames: list of equally sized 2D arrays (ED->ES order for sequences). Returns (logits on 256 grid, ms)."""
    cfg, model = get_model(mid)
    if len({f.shape for f in frames}) != 1:
        raise ValueError("all frames must have the same size")
    t0 = time.perf_counter()
    if cfg["kind"] in SINGLE_FRAME_KINDS:
        X = torch.stack([_prep_frame(f) for f in frames]).to(DEVICE)
        outs = []
        for i in range(0, len(X), 16):
            with B.amp(DEVICE):
                outs.append(model(X[i:i + 16]).float())
        logits = torch.cat(outs)
    else:
        X = _prep_sequence(frames).to(DEVICE)
        with B.amp(DEVICE):
            logits = model(X, [len(frames)]).float()
    _sync()
    return logits, (time.perf_counter() - t0) * 1000


def to_native_masks(logits, shape):
    up = F.interpolate(logits, size=shape, mode="bilinear", align_corners=False).argmax(1) == 1
    return [B.postprocess(m) for m in up.cpu().numpy()]


# ----------------------------------------------------------------------------- rendering helpers
def frame_jpeg_b64(img):
    a = img.astype(np.float32)
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    a = np.clip((a - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def contours(mask, step=2):
    """Polylines [[x, y], ...] in pixel coordinates of the native image."""
    out = []
    if mask is None or not mask.any():
        return out
    for c in find_contours(np.pad(mask.astype(float), 1), 0.5):
        c = c[::step] - 1
        out.append([[round(float(p[1]), 1), round(float(p[0]), 1)] for p in c])
    return out


def curve_stats(a):
    a = np.asarray(a, float)
    m = a.mean() + 1e-8
    jitter = float(np.mean(np.abs(np.diff(a, 2))) / m * 100) if len(a) > 2 else None
    viol = float(np.mean(np.diff(a) > 0.02 * m) * 100) if len(a) > 1 else None
    return jitter, viol


def analyse(mid, frames, spacing=None, gt=None, labels=None):
    """Full result for the UI: per-frame image + contours + area (+ metrics vs GT) and sequence summary."""
    logits, ms = run(mid, frames)
    preds = to_native_masks(logits, frames[0].shape)
    px = float(np.prod(spacing)) if spacing else None
    out_frames = []
    for i, (img, p) in enumerate(zip(frames, preds)):
        fr = dict(index=i, label=(labels[i] if labels else None), image=frame_jpeg_b64(img),
                  pred=contours(p), area_px=int(p.sum()),
                  area_mm2=round(p.sum() * px, 1) if px else None)
        if gt is not None and gt[i] is not None:
            g = gt[i]
            fr["gt"] = contours(g)
            fr["gt_area_mm2"] = round(g.sum() * px, 1) if px else None
            fr["gt_area_px"] = int(g.sum())
            m = B.lv_metrics(p, g, spacing or (1.0, 1.0))
            fr["metrics"] = {k: (round(v, 4) if v == v else None) for k, v in m.items()
                             if k in ("Dice", "IoU", "HD", "HD95", "ASD", "Precision", "Recall")}
            fr["metrics_unit"] = "mm" if spacing else "px"
        out_frames.append(fr)
    areas = [f["area_mm2"] if px else f["area_px"] for f in out_frames]
    jit, viol = curve_stats(areas)
    summary = dict(n_frames=len(frames), height=int(frames[0].shape[0]), width=int(frames[0].shape[1]),
                   spacing=spacing, area_unit="mm²" if px else "px", latency_ms=round(ms, 1),
                   ms_per_frame=round(ms / len(frames), 1), device=str(DEVICE), jitter_pct=jit,
                   growth_steps_pct=viol)
    if len(areas) > 1 and areas[0] > 0:
        summary["fac_pct"] = round((areas[0] - areas[-1]) / areas[0] * 100, 1)   # fractional area change ED->ES
    if gt is not None and all(g is not None for g in gt) and len(gt) > 1:
        ga = [f["gt_area_mm2"] if px else f["gt_area_px"] for f in out_frames]
        summary["gt_jitter_pct"], summary["gt_growth_steps_pct"] = curve_stats(ga)
        if ga[0] > 0:
            summary["gt_fac_pct"] = round((ga[0] - ga[-1]) / ga[0] * 100, 1)
    return dict(model=mid, frames=out_frames, summary=summary), preds


# ----------------------------------------------------------------------------- built-in CAMUS examples
def _cfg(path):
    info = {}
    if os.path.exists(path):
        for line in open(path):
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
    return info


def list_examples():
    out = []
    if not os.path.isdir(EXAMPLES_DIR):
        return out
    for pid in sorted(os.listdir(EXAMPLES_DIR)):
        pdir = os.path.join(EXAMPLES_DIR, pid)
        if not os.path.isdir(pdir):
            continue
        views = {}
        for v in ("2CH", "4CH"):
            info = _cfg(os.path.join(pdir, f"Info_{v}.cfg"))
            if info:
                views[v] = dict(quality=info.get("ImageQuality"), frames=int(info.get("NbFrame", 0) or 0),
                                frame_rate=float(info.get("FrameRate", 0) or 0))
        info4 = _cfg(os.path.join(pdir, "Info_4CH.cfg"))
        out.append(dict(id=pid, ef=float(info4["EF"]) if "EF" in info4 else None, sex=info4.get("Sex"),
                        age=info4.get("Age"), views=views))
    return out


def _read(path):
    im = sitk.ReadImage(path)
    arr = np.squeeze(sitk.GetArrayFromImage(im))
    sp = tuple(float(s) for s in im.GetSpacing()[::-1])[-2:]
    return arr, sp


def load_example(pid, view, mode):
    """mode: 'ED', 'ES' or 'sequence'. Sequences are oriented ED->ES using Info_*.cfg."""
    pdir = os.path.join(EXAMPLES_DIR, pid)
    if not os.path.isdir(pdir) or view not in ("2CH", "4CH"):
        raise FileNotFoundError("unknown example")
    if mode in ("ED", "ES"):
        img, sp = _read(os.path.join(pdir, f"{pid}_{view}_{mode}.nii.gz"))
        gt, _ = _read(os.path.join(pdir, f"{pid}_{view}_{mode}_gt.nii.gz"))
        return [img], sp, [gt == 1], [mode], dict(gt_kind="expert")
    seq, sp = _read(os.path.join(pdir, f"{pid}_{view}_half_sequence.nii.gz"))
    info = _cfg(os.path.join(pdir, f"Info_{view}.cfg"))
    ed, es = int(info.get("ED", 1)), int(info.get("ES", len(seq)))
    gseq = None
    gp = os.path.join(pdir, f"{pid}_{view}_half_sequence_gt.nii.gz")
    if os.path.exists(gp):
        gseq, _ = _read(gp)
    if ed > es:
        seq = seq[::-1]
        gseq = gseq[::-1] if gseq is not None else None
    frames = list(seq)
    gt = [None] * len(frames)
    if gseq is not None:
        gt = [g == 1 for g in gseq]
    # the two end frames carry the expert tracings; the rest are the dataset's per-frame (non-expert) masks
    eg, _ = _read(os.path.join(pdir, f"{pid}_{view}_ED_gt.nii.gz"))
    sg, _ = _read(os.path.join(pdir, f"{pid}_{view}_ES_gt.nii.gz"))
    gt[0], gt[-1] = eg == 1, sg == 1
    labels = ["ED"] + [None] * (len(frames) - 2) + ["ES"]
    return frames, sp, gt, labels, dict(gt_kind="expert at ED/ES, dataset per-frame masks in between",
                                         frame_rate=float(info.get("FrameRate", 0) or 0))


def patient_ef(mid, pid):
    """Biplane Simpson's EF from the model's ED/ES masks on both views, vs the same code on expert masks."""
    if EP is None:
        raise RuntimeError("Simpson's code (camus_eval_plus.py) not available")
    cfg = load_config(mid)
    pred, gtm, sps, t_ms = {}, {}, {}, 0.0
    for v in ("2CH", "4CH"):
        if cfg["kind"] in SINGLE_FRAME_KINDS:
            for ph in ("ED", "ES"):
                fr, sp, gt, _, _ = load_example(pid, v, ph)
                logits, ms = run(mid, fr)
                t_ms += ms
                pred[(v, ph)] = to_native_masks(logits, fr[0].shape)[0]
                gtm[(v, ph)] = gt[0]
                sps[v] = sp
        else:
            fr, sp, gt, _, _ = load_example(pid, v, "sequence")
            logits, ms = run(mid, fr)
            t_ms += ms
            masks = to_native_masks(logits, fr[0].shape)
            pred[(v, "ED")], pred[(v, "ES")] = masks[0], masks[-1]
            gtm[(v, "ED")], gtm[(v, "ES")] = gt[0], gt[-1]
            sps[v] = sp
    p = EP.edv_esv_ef(pred, sps)
    g = EP.edv_esv_ef(gtm, sps)
    ref = _cfg(os.path.join(EXAMPLES_DIR, pid, "Info_4CH.cfg")).get("EF")
    r = lambda x: None if x != x else round(float(x), 1)
    return dict(model=mid, patient=pid, pred=dict(edv=r(p[0]), esv=r(p[1]), ef=r(p[2])),
                expert=dict(edv=r(g[0]), esv=r(g[1]), ef=r(g[2])), reference_ef=float(ref) if ref else None,
                latency_ms=round(t_ms, 1))
