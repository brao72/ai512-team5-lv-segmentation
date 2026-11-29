#!/bin/bash
# Copies trained runs from the workstation into models/<id>/.
# Step 1, ON THE WORKSTATION (WSL), stage the runs on the Windows side:
#   mkdir -p /mnt/c/Users/IPSA/echoseg_runs && cp -r ~/camus/runs/* /mnt/c/Users/IPSA/echoseg_runs/
# Step 2, ON THE MAC, run this script:  ./fetch_models.sh
set -e
cd "$(dirname "$0")"
SSH_OPTS="-o RemoteCommand=none -o RequestTTY=no"
get () {   # get <run folder on workstation> <model id> <weights file name in that run>
  local run=$1 id=$2 w=$3
  echo "== $run -> models/$id"
  scp $SSH_OPTS "ws:echoseg_runs/$run/$w" "models/$id/model.pt" || { echo "   (no weights for $run yet, skipped)"; return; }
  for f in summary.json per_case.csv qualitative.png temporal.json; do
    scp $SSH_OPTS "ws:echoseg_runs/$run/$f" "models/$id/" 2>/dev/null || true
  done
}
get unet_ws         unet           unet.pt
get mamba_official  hybrid_mamba   unet.pt
get temporal_official temporal_mamba model.pt
get temporal_n1n2   tm_physdt      model.pt
echo; echo "Done. Restart ./start.sh to load the models."
