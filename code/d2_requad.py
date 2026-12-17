"""Corrected quadrature of the psi-term of the dual certificate (values in Table 2 of the paper).
d2_dual_certificate.py integrates psibar over a midpoint grid whose last cell overshoots zeta = 0, which makes the
certificate slightly too small (still a valid lower bound). Here the deterministic terms are recomputed on a
grid that ends exactly at 0; the Monte Carlo term1 is taken unchanged from the saved runs (../data/d2_1d.json, ../data/d2_2d_B40000.json)."""
import os, sys, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import d2_dual_certificate as d2
OUT = d2.OUT

def psi_int(pot, k=None, N=400000):
    h = pot.reach / N; y = -pot.reach + (np.arange(N) + 0.5) * h          # cells tile [-reach, 0] exactly
    w = np.exp(-y ** 2 / (2 * k)) if k else 1.0
    return float(np.sum(pot.psibar(y) * w) * h)

def phi_int(pot, k=None, N=400000):
    a = pot.K * pot.s; h = 2 * a / N; z = -a + (np.arange(N) + 0.5) * h
    w = np.exp(-z ** 2 / (2 * k)) if k else 1.0
    return float(np.sum(pot.phibar(z) * (1 - d2.Phi(z / pot.s)) * w) * h)

res = {}
K = 3.0
p1 = d2.Pot(math.sqrt(math.pi), K); p2 = d2.Pot(d2.S2D, K)
vK = (phi_int(p1) + psi_int(p1)) / p1.s ** 3
res["vK_over_J"] = vK / d2.JSTAR
print(f"v_K/s^3 = {vK:.5f}, ratio to J = {vK / d2.JSTAR:.4f}")
# 1-D: term1 from the saved exact run; term2 recomputed
one = json.load(open(os.path.join(OUT, "d2_1d.json"))); rows = []
for r in one:
    k = r["k"]; sk = math.sqrt(k)
    N = 400000; h = p1.reach / N; y = -p1.reach + (np.arange(N) + 0.5) * h
    t2 = 2 * float(np.sum(p1.psibar(y) * np.exp(-(y / sk) ** 2 / 2)) * h) / math.sqrt(2 * math.pi)
    rows.append({"k": k, "term1": r["term1"], "term2_old": r["term2"], "term2": t2, "dual_old": r["dual"], "dual": r["term1"] + t2})
    print(f"1-D k={k}: dual {r['dual']:.4f} -> {r['term1'] + t2:.4f}")
res["1d"] = rows; res["1d_limit_pred"] = 2 * (1 / math.sqrt(2 * math.pi)) * vK * p1.s ** 3
print("1-D limit prediction 2 rho(0) v_K =", round(res["1d_limit_pred"], 4))
two = json.load(open(os.path.join(OUT, "d2_2d_B40000.json"))); rows = []
for r in two:
    k = r["k"]; rmin, rplus = d2.geom2d(p2, k)
    t2 = 6 * d2.tailmass(rplus) / math.sqrt(2 * math.pi) * psi_int(p2, k)
    t1m = 6 * d2.tailmass(rmin) / math.sqrt(2 * math.pi) * phi_int(p2, k)
    rows.append({"k": k, "term1": r["term1"], "se_term1": r["se_term1"], "term1_model": t1m, "term2_old": r["term2"], "term2": t2,
                 "dual_old": r["dual"], "dual": r["term1"] + t2, "dual_model": t1m + t2})
    print(f"2-D k={k}: dual {r['dual']:.4f} -> {r['term1'] + t2:.4f} (se {r['se_term1']:.4f}), model {t1m + t2:.4f}, term1/model {r['term1'] / t1m:.4f}")
res["2d"] = rows
last = rows[-1]; lo = last["dual"] - 2 * last["se_term1"]
print(f"2-D k={last['k']}: dual-2se = {lo:.4f}; /C_L = {lo / d2.CL_2D:.4f}; dual/C_U = {last['dual'] / d2.CU_2D:.4f}; limit ratio = {vK / d2.JSTAR:.4f}")
json.dump(res, open(os.path.join(OUT, "d2_requad.json"), "w"), indent=1)
