#!/bin/bash
# Copies trained runs from ../echoseg_runs (next to this folder) into models/<id>/.
set -e
cd "$(dirname "$0")"
RUNS="${1:-../echoseg_runs}"
put () {   # put <run folder> <model id> <weights file in that run>
  local run=$1 id=$2 w=$3
  if [ ! -f "$RUNS/$run/$w" ]; then echo "skip  $run (no $w)"; return; fi
  cp "$RUNS/$run/$w" "models/$id/model.pt"
  for f in summary.json per_case.csv qualitative.png temporal.json; do
    [ -f "$RUNS/$run/$f" ] && cp "$RUNS/$run/$f" "models/$id/"
  done
  echo "ok    $run -> models/$id"
}
put unet_ws           unet           unet.pt
put mamba_official    hybrid_mamba   unet.pt
put temporal_official temporal_mamba model.pt
put temporal_n1n2     tm_physdt      model.pt
