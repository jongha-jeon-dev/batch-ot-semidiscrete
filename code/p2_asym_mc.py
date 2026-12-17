"""Asymmetric 2-D model (Table 1 of the paper): LB of W2^2(pi_bar_k, pi*) for iid and stratified labels."""
import os, sys, json, time
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
G = json.load(open(os.path.join(D, "..", "data", "p2_geometry.json")))
Y = np.array([[0.0, 1.2], [-1.0, -0.3], [0.8, -0.6]]); NU = np.array([0.5, 0.3, 0.2])
gs = np.array(G["g"]); P = np.array(G["p"]); RAY = {tuple(int(c) for c in k): np.array(v) for k, v in G["rays"].items()}
ETA2 = min(np.sum((Y[j] - Y[l]) ** 2) for j in range(3) for l in range(j + 1, 3))
CELL_RAYS = {a: [RAY[pr] for pr in RAY if a in pr] for a in range(3)}
Yn = (Y ** 2).sum(1)

def solve(X, n):
    k = len(X); C = (X ** 2).sum(1)[:, None] - 2 * X @ Y.T + Yn[None, :]
    n1, n2 = n[0], n[1]
    def inner(g1):
        t = C[:, 1] - np.minimum(C[:, 0] - g1, C[:, 2])
        if n2 == 0: g2 = t.min() - 1
        elif n2 == k: g2 = t.max() + 1
        else:
            q = np.partition(t, [n2 - 1, n2]); g2 = 0.5 * (q[n2 - 1] + q[n2])
        return np.argmin(C - np.array([g1, g2, 0.0]), 1)
    lo, hi = -500.0, 500.0
    for _ in range(200):
        g1 = 0.5 * (lo + hi); lab = inner(g1); c1 = int((lab == 0).sum())
        if c1 == n1: break
        if c1 < n1: lo = g1
        else: hi = g1
    return lab, bool((np.bincount(lab, minlength=3) == n).all())

def lb(X, lab):
    cell = np.argmin((X ** 2).sum(1)[:, None] - 2 * X @ Y.T + Yn[None, :] - gs[None, :], 1)
    mis = lab != cell; out = np.zeros(len(X))
    if mis.any():
        Z = X[mis] - P; am = lab[mis]; r2 = (Z ** 2).sum(1); d2 = np.full(len(Z), np.inf)
        for a in range(3):
            s = am == a
            for u in CELL_RAYS[a]:
                pr = np.maximum(Z[s] @ u, 0); d2[s] = np.minimum(d2[s], r2[s] - pr ** 2)
        out[mis] = np.minimum(d2, ETA2)
    return mis.mean(), out.mean()

def run(ks, strat, B, rng):
    rows = []; per = {}
    for k in ks:
        t0 = time.time(); o = np.zeros((B, 2)); bad = 0
        for b in range(B):
            X = rng.standard_normal((k, 2))
            n = np.round(NU * k).astype(int) if strat else rng.multinomial(k, NU)
            lab, ok = solve(X, n); bad += (not ok); o[b] = lb(X, lab)
        per[k] = o; m = o.mean(0); se = o.std(0, ddof=1) / np.sqrt(B)
        rows.append({"k": k, "strat": strat, "bad": bad, "mis": m[0], "LB": m[1], "k15LB": k ** 1.5 * m[1], "k15se": k ** 1.5 * se[1]})
        print(f"{'strat' if strat else 'iid'} k={k} bad={bad} mis={m[0]:.4e} k^1.5LB={k**1.5*m[1]:.4f}(±{k**1.5*se[1]:.4f}) [{time.time()-t0:.0f}s]", flush=True)
    sl = np.polyfit(np.log(ks), np.log([per[k][:, 1].mean() for k in ks]), 1)[0]
    return rows, sl

if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rng = np.random.default_rng(20261203); res = {}
    for strat, ks, pred, band in [(False, [256, 1024, 4096], 2.315, (2.08, 2.55)), (True, [260, 1030, 4100], 0.819, (0.74, 0.90))]:
        rows, sl = run(ks, strat, B, rng); v = rows[-1]["k15LB"]
        ok = (-1.65 <= sl <= -1.35) and (band[0] <= v <= band[1])
        print(f"slope={sl:.4f} last k^1.5LB={v:.4f} pred={pred} -> {'within' if ok else 'outside'} the predicted range")
        res["strat" if strat else "iid"] = {"rows": rows, "slope": float(sl), "pred": pred, "pass": bool(ok)}
    json.dump(res, open(os.path.join(D, "..", "data", f"p2_asym_B{B}.json"), "w"), indent=1)
