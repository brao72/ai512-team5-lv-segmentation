#!/bin/bash
# One-time setup: a Python virtual environment with everything EchoSeg needs.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo
echo "Setup done. Start EchoSeg with:  ./start.sh"
