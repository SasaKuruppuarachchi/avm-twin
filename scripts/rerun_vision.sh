#!/usr/bin/env bash
# Re-run only the vision-dependent results (Exp. 3, end-to-end mission, clips, figures).
set -e
cd "$(dirname "$0")/.."
PY=${ISAAC_PY:-$HOME/isaacsim/python.sh}
mkdir -p results logs
echo "[1/4] Exp 3";    $PY scripts/exp3_landing_mc.py --n 20 --vision render > logs/exp3.log 2>&1
echo "[2/4] mission";  $PY scripts/run_mission.py --strategy proposed --vision render --env industrial \
                          --seed 3 --out results/mission_full.json > logs/mission.log 2>&1
echo "[3/4] figures";  $PY scripts/make_figures.py > logs/figures.log 2>&1
echo "[4/4] clips";    $PY scripts/render_clips.py > logs/render_clips.log 2>&1
echo done
