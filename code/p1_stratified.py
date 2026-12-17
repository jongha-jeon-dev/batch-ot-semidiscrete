"""Stratified labels n = k/3 in the symmetric 2-D model (Proposition on labels; Table 1 of the paper).
Predicted limit of k^1.5 LB: 0.809. Writes ../data/p1_stratified.json."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_plan_rate_2d import solve_batch, stats, slope
B = 20000; ks = [258, 1026, 4098]; rng = np.random.default_rng(20261202); rows = []; per = {}
for k in ks:
    t0 = time.time(); n = np.array([k // 3] * 3); o = np.zeros((B, 3)); bad = 0
    for b in range(B):
        X = rng.standard_normal((k, 2)); lab, ok = solve_batch(X, n); bad += (not ok); o[b] = stats(X, lab)
    per[k] = o; m = o.mean(0); se = o.std(0, ddof=1) / np.sqrt(B)
    rows.append({"k": k, "bad": bad, "mis": m[0], "LB": m[1], "seLB": se[1], "k15LB": k**1.5*m[1], "k15seLB": k**1.5*se[1]})
    print(f"k={k} bad={bad} mis={m[0]:.4e} k^1.5LB={k**1.5*m[1]:.4f}(±{k**1.5*se[1]:.4f}) [{time.time()-t0:.0f}s]", flush=True)
print("slope LB:", slope(np.array(ks), [per[k][:, 1].mean() for k in ks]))
v = rows[-1]["k15LB"]; print("k^1.5 LB at the largest k:", v, "(predicted 0.809)")
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "p1_stratified.json"), "w"), indent=1)
