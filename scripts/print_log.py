import json, sys
d = json.load(open(sys.argv[1])); t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0; t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
step = int(sys.argv[4]) if len(sys.argv) > 4 else 10
for r in d['log'][::step]:
    if t0 <= r['t'] <= t1:
        print(f"{r['t']:6.2f} {r['phase']:9s} x={r['x']:+.3f} y={r['y']:+.3f} z={r['z']:.3f} sF={r['sF']:.2f} sB={r['sB']:.2f} jaw={r['jaw']:.2f} "
              f"thr={r['thrust']:5.1f} turn={r['turn']:6.2f} valve={r['valve']:6.2f} rack={r['rack']:.4f} r={r['roll']:+.1f} p={r['pitch']:+.1f} yaw={r['yaw']:+.1f} ff={r.get('slotF',0):.1f}")
