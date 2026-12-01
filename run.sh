#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

export PYTORCH_ENABLE_MPS_FALLBACK=1

python -m sim.fetch_basemap
python -m sim.make_scene
python -m sim.make_flight
python -m perception.detect
python -m georef.project
python -m georef.evaluate
python -m perception.detect_real
python -m georef.project_real

if [[ "${AEGIS_PIPELINE_ONLY:-0}" != "1" ]]; then
  streamlit run dashboard/app.py --server.port 8501 --server.headless true
fi
