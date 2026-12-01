#!/usr/bin/env bash
# Reproduce every simulation result in the paper (Isaac Sim 6.0.1, RTX GPU). ~1.5-2 h on one workstation.
#   bash scripts/run_all.sh            # all experiments + figures + LaTeX macros
#   SKIP_EXP3=1 bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
PY=${ISAAC_PY:-$HOME/isaacsim/python.sh}
mkdir -p results logs
python3 avm/gripper_geom.py                                                     # writes assets/cad/gripper_spec.json
echo "[1/6] Exp 1 bench flip-test replica";      $PY scripts/exp1_flip_test.py --out results/exp1_flip.json            > logs/exp1.log 2>&1
echo "[2/6] Exp 2 capture envelope";             $PY scripts/exp2_capture_envelope.py --dy=-0.09:0.09:0.0075 --yaw 0,5,10,15,20,25 > logs/exp2.log 2>&1
if [ -z "$SKIP_EXP3" ]; then
echo "[3/6] Exp 3 terminal-guidance Monte Carlo"; $PY scripts/exp3_landing_mc.py --n 20 --vision render             > logs/exp3.log 2>&1
echo "[3b/6] Exp 3b TACG ablation (4 Hz / 0.45 s)"; $PY scripts/exp3_landing_mc.py --n 40 --vision render \
    --strategies proposed_rpi,rpi_noalign,rpi_nogate,rpi_nofunnel,baseline,funnel,baseline_ga,funnel_ga \
    --out results/exp3_ablation_render.json > logs/exp3_ablation.log 2>&1
fi
echo "[4/6] Exp 4 hover vs docked";              $PY scripts/exp4_hover_vs_docked.py --mode docked > logs/exp4_docked.log 2>&1
                                                $PY scripts/exp4_hover_vs_docked.py --mode hover  > logs/exp4_hover.log 2>&1
                                                $PY scripts/exp4b_anchor_capacity.py              > logs/exp4b.log 2>&1
for x in 0.015 0.025 0.035 0.045 0.055 -0.035; do                               # turner along-pipe tolerance
    $PY scripts/exp4_hover_vs_docked.py --mode docked --torques 0.5 --xoff $x --out results/exp4_xoff_$x.json > logs/exp4_xoff.log 2>&1
done
echo "[5/6] End-to-end mission (rendered vision)"; $PY scripts/run_mission.py --strategy proposed --vision render --env industrial \
                                                  --seed 3 --out results/mission_full.json > logs/mission.log 2>&1
echo "[6/6] Figures + LaTeX macros";             $PY scripts/make_figures.py > logs/figures.log 2>&1 || python3 scripts/make_figures.py
$PY scripts/make_method_figure.py >> logs/figures.log 2>&1 || python3 scripts/make_method_figure.py
echo "done: results/ and results/figures/"
