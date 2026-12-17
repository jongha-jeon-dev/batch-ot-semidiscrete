"""Rate of W2^2(pi_bar_k, pi*) in the symmetric 2-D model (Table 1 and Fig. 3 of the paper). numpy only.
Usage: python d1_plan_rate_2d.py [B]   (B batches per k; the paper uses B=20000) -> ../data/d1_B{B}.json
2-D semidiscrete: mu=N(0,I2), nu=Unif{3 atoms on unit circle at 90,210,330 deg}.
Expected minibatch OT plan pi_bar_k sampled exactly; LB/UB of W2^2(pi_bar_k, pi*) by MC."""
import os, sys, json, time
import numpy as np

ANG = np.deg2rad([90.0, 210.0, 330.0])
Y = np.stack([np.cos(ANG), np.sin(ANG)], 1)                      # atoms
# boundary ray between cells a and b: bisector direction (unit) of y_a, y_b
U = {}
for a in range(3):
    for b in range(3):
        if a != b:
            v = Y[a] + Y[b]; U[(a, b)] = v / np.linalg.norm(v)
RAYS = {a: [U[(a, b)] for b in range(3) if b != a] for a in range(3)}  # two boundary rays of cell a


def solve_batch(X, n):
    """exact 3-label capacitated assignment, cost -2<x,y_j>. returns labels, ok flag."""
    k = len(X); C = -2.0 * X @ Y.T
    n1, n2 = n[0], n[1]

    def inner(g1):
        m = np.minimum(C[:, 0] - g1, C[:, 2])
        t = C[:, 1] - m                                            # label 2 iff g2 > t
        if n2 == 0:
            g2 = t.min() - 1.0
        elif n2 == k:
            g2 = t.max() + 1.0
        else:
            p = np.partition(t, [n2 - 1, n2]); g2 = 0.5 * (p[n2 - 1] + p[n2])
        lab = np.argmin(C - np.array([g1, g2, 0.0]), 1)
        return lab

    lo, hi = -50.0, 50.0
    for _ in range(200):
        g1 = 0.5 * (lo + hi); lab = inner(g1); c1 = int((lab == 0).sum())
        if c1 == n1: break
        if c1 < n1: lo = g1
        else: hi = g1
    cnt = np.bincount(lab, minlength=3)
    return lab, bool((cnt == n).all())


def stats(X, lab):
    cell = np.argmax(X @ Y.T, 1)
    mis = lab != cell
    lb = np.zeros(len(X)); ub = np.zeros(len(X))
    if mis.any():
        Xm = X[mis]; am = lab[mis]; bm = cell[mis]; r2 = (Xm ** 2).sum(1)
        d2 = np.full(len(Xm), np.inf)
        for a in range(3):
            s = am == a
            if not s.any(): continue
            for u in RAYS[a]:
                pr = np.maximum(Xm[s] @ u, 0.0); d2[s] = np.minimum(d2[s], r2[s] - pr ** 2)
        lb[mis] = np.minimum(d2, 3.0)
        uu = np.array([U[(a, b)] for a, b in zip(am, bm)])
        cr = Xm[:, 0] * uu[:, 1] - Xm[:, 1] * uu[:, 0]               # signed dist to line
        ub[mis] = 4.0 * cr ** 2
    return mis.mean(), lb.mean(), ub.mean()


def run_k(k, B, rng):
    out = np.zeros((B, 3)); bad = 0
    for b in range(B):
        X = rng.standard_normal((k, 2)); n = rng.multinomial(k, [1 / 3] * 3)
        lab, ok = solve_batch(X, n); bad += (not ok)
        out[b] = stats(X, lab)
    return out, bad


def slope(ks, v):
    return np.polyfit(np.log(ks), np.log(v), 1)[0]


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    ks = [16, 64, 256, 1024, 4096]
    rng = np.random.default_rng(20261201)
    per = {}; summ = []
    for k in ks:
        t0 = time.time(); o, bad = run_k(k, B, rng); per[k] = o
        m = o.mean(0); se = o.std(0, ddof=1) / np.sqrt(B)
        row = {"k": k, "B": B, "bad": bad, "mis": m[0], "LB": m[1], "UB": m[2], "se_LB": se[1], "se_UB": se[2],
               "k15LB": k ** 1.5 * m[1], "k15UB": k ** 1.5 * m[2], "UB_LB": m[2] / m[1]}
        summ.append(row)
        print(f"k={k:5d} bad={bad} mis={m[0]:.4e} LB={m[1]:.4e}(±{se[1]:.1e}) UB={m[2]:.4e}(±{se[2]:.1e}) "
              f"k^1.5LB={row['k15LB']:.4f} k^1.5UB={row['k15UB']:.4f} UB/LB={row['UB_LB']:.3f} [{time.time()-t0:.0f}s]", flush=True)
    kk = np.array(ks[-3:]); res = {}
    brng = np.random.default_rng(7)
    for j, name in [(0, "mis"), (1, "LB"), (2, "UB")]:
        pt = slope(kk, [per[k][:, j].mean() for k in kk])
        bs = [slope(kk, [per[k][brng.integers(0, B, B), j].mean() for k in kk]) for _ in range(200)]
        lo, hi = np.percentile(bs, [2.5, 97.5]); res[name] = (pt, lo, hi)
        print(f"slope {name} (k=256..4096): {pt:.4f}  95%CI [{lo:.4f}, {hi:.4f}]")
    ok = all(-1.65 <= res[n][0] <= -1.35 for n in ("LB", "UB"))
    print("slope near -3/2:", "yes" if ok else "no")
    od = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    json.dump({"summary": summ, "slopes": res, "pass": ok}, open(os.path.join(od, f"d1_B{B}.json"), "w"), indent=1)
