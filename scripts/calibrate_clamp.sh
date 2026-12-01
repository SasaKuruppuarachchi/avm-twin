#!/usr/bin/env bash
# Grid calibration of the clamp contact model against the hardware bench flip test (Exp. 1).
# Parameters: pad friction mu (rubber on PVC) x compliant slot-stop stiffness k_slot (printed slot, 0.5 mm clearance).
# Usage: bash scripts/calibrate_clamp.sh  -> results/calib/grid4_*.json + results/calib/summary4.txt
cd "$(dirname "$0")/.."
ISAAC_PY=${ISAAC_PY:-$HOME/isaacsim/python.sh}
mkdir -p results/calib
for stop in 0.068 0.070; do
for k in 30000 80000; do
  for mu in 0.45 0.6; do
    $ISAAC_PY scripts/exp1_flip_test.py --loads 1.0,1.5,2.0 --slot 0.0 --friction $mu --kslot $k --clear 0.0005 \
      --stop $stop --out results/calib/grid4_s${stop}_k${k}_mu${mu}.json > /dev/null 2>&1
  done
done
done
$ISAAC_PY -c "
import json,glob,math
rows=[]
hw={1.0:850.625,1.5:1146.49,2.0:1405.38}
for f in sorted(glob.glob('results/calib/grid4_*.json')):
    d=json.load(open(f)); sim={c['W']:c['torque_Nmm'] for c in d['crit'] if c}
    e=[(sim.get(w,9999)-hw[w]) for w in hw]
    rmse=math.sqrt(sum(x*x for x in e)/len(e)); rows.append((rmse,str(d['params'].get('stop'))+' k='+str(d['params']['kslot']),d['params']['friction'],[round(sim.get(w,0)) for w in hw]))
rows.sort()
open('results/calib/summary4.txt','w').write('\n'.join(f'rmse={r[0]:7.1f} kslot={r[1]} mu={r[2]} sim={r[3]}' for r in rows))
print(open('results/calib/summary4.txt').read())
" 2>/dev/null | grep rmse
