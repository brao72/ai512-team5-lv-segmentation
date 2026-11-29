"""
EchoSeg local server: JSON API under /api, the single-file interface (ui/index.html) at /.
Run:  python engine/app.py      (then open http://127.0.0.1:8000)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

import details  # noqa: E402
import inference as I  # noqa: E402

app = FastAPI(title="EchoSeg API", description="LV segmentation models trained on CAMUS")


def _check(mid):
    if mid not in I.list_model_ids():
        raise HTTPException(404, f"no model '{mid}'")
    cfg = I.load_config(mid)
    if not cfg["available"]:
        raise HTTPException(409, f"'{cfg.get('name', mid)}' has no trained weights yet: "
                                 f"put them in models/{mid}/{cfg.get('weights', 'model.pt')}")
    return cfg


@app.get("/api/health")
def health():
    return {"ok": True, "device": str(I.DEVICE), "models": I.list_model_ids()}


@app.get("/api/models")
def models():
    return [details.model_card(m) for m in I.list_model_ids()]


@app.get("/api/models/{mid}")
def model(mid: str):
    if mid not in I.list_model_ids():
        raise HTTPException(404, f"no model '{mid}'")
    return details.model_detail(mid)


@app.get("/api/models/{mid}/files/{name}")
def model_file(mid: str, name: str):
    if mid not in I.list_model_ids() or name not in ("qualitative.png",):
        raise HTTPException(404)
    p = os.path.join(I.MODELS_DIR, mid, name)
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/examples")
def examples():
    return I.list_examples()


@app.post("/api/models/{mid}/examples/{pid}")
def run_example(mid: str, pid: str, view: str = Form("4CH"), mode: str = Form("sequence")):
    cfg = _check(mid)
    try:
        frames, sp, gt, labels, meta = I.load_example(pid, view, mode)
    except FileNotFoundError:
        raise HTTPException(404, "unknown example")
    res, _ = I.analyse(mid, frames, sp, gt, labels)
    res["source"] = dict(kind="example", patient=pid, view=view, mode=mode, **meta)
    if cfg["kind"] == "temporal" and len(frames) == 1:
        res["warning"] = "Temporal models are built for ED→ES sequences; a single frame gives them no temporal context."
    return res


@app.post("/api/models/{mid}/examples/{pid}/ef")
def run_example_ef(mid: str, pid: str):
    _check(mid)
    try:
        return I.patient_ef(mid, pid)
    except FileNotFoundError:
        raise HTTPException(404, "unknown example")


@app.post("/api/models/{mid}/predict")
async def predict(mid: str, images: list[UploadFile] = File(...), ground_truth: list[UploadFile] | None = File(None),
                  reverse: bool = Form(False)):
    cfg = _check(mid)
    frames, spacing = [], None
    for f in sorted(images, key=lambda u: u.filename or ""):
        try:
            fr, sp = I.read_upload(f.filename or "upload", await f.read())
        except ValueError as e:
            raise HTTPException(400, str(e))
        frames += fr
        spacing = spacing or sp
    if not frames:
        raise HTTPException(400, "no frames found in the upload")
    if len({fr.shape for fr in frames}) != 1:
        raise HTTPException(400, "all frames must have the same size")
    gt = None
    if ground_truth:
        g = []
        for f in sorted(ground_truth, key=lambda u: u.filename or ""):
            fr, _ = I.read_upload(f.filename or "gt", await f.read())
            g += [I.gt_to_lv(x) for x in fr]
        if len(g) == len(frames) and all(x.shape == frames[0].shape for x in g):
            gt = g
        else:
            raise HTTPException(400, f"ground truth has {len(g)} frame(s) of a different size or count "
                                     f"than the {len(frames)} input frame(s)")
    if reverse:
        frames = frames[::-1]
        gt = gt[::-1] if gt else None
    labels = (["ED"] + [None] * (len(frames) - 2) + ["ES"]) if len(frames) > 1 else None
    res, _ = I.analyse(mid, frames, spacing, gt, labels)
    res["source"] = dict(kind="upload", files=[f.filename for f in images],
                         spacing_known=spacing is not None)
    if cfg["kind"] == "temporal" and len(frames) == 1:
        res["warning"] = "Temporal models are built for ED→ES sequences; a single frame gives them no temporal context."
    if spacing is None:
        res.setdefault("notes", []).append("No pixel spacing in PNG/JPG files, so areas and distances are in pixels.")
    return res


UI_FILE = os.path.join(I.ROOT, "ui", "index.html")


@app.get("/")
def ui():
    """The single-file interface (ui/index.html): no build step, no external assets."""
    if os.path.isfile(UI_FILE):
        return FileResponse(UI_FILE, headers={"Cache-Control": "no-cache"})
    raise HTTPException(404, "ui/index.html is missing")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"EchoSeg on http://127.0.0.1:{port}  (device: {I.DEVICE})")
    uvicorn.run(app, host="127.0.0.1", port=port)
