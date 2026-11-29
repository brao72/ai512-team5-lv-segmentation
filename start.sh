#!/bin/bash
# Starts the EchoSeg server and opens the site in your browser.
cd "$(dirname "$0")"
source .venv/bin/activate
(sleep 4 && open "http://127.0.0.1:8000") &
python engine/app.py
