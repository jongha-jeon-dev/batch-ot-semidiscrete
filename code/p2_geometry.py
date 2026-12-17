"""P2 geometry: asymmetric 2-D, mu=N(0,I2), 3 atoms, weights nu. Population g*, faces, H, V, Lambda, C_L (Theorems 1 and 2 of the paper)."""
import math, json, os
import numpy as np
Y = np.array([[0.0, 1.2], [-1.0, -0.3], [0.8, -0.6]]); NU = np.array([0.5, 0.3, 0.2])
erfc = np.frompyfunc(math.erfc, 1, 1)
Phibar = lambda a: np.array(erfc(np.asarray(a, dtype=float) / math.sqrt(2)), dtype=float) / 2
PAIRS = [(0, 1), (0, 2), (1, 2)]

def geom(g):
    A = np.array([2 * (Y[l] - Y[0]) for l in (1, 2)])
    b = np.array([Y[l] @ Y[l] - Y[0] @ Y[0] - (g[l] - g[0]) for l in (1, 2)])
    p = np.linalg.solve(A, b)
    rays = {}
    for j, l in PAIRS:
        m = 3 - j - l; d = Y[l] - Y[j]; u = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        if u @ (Y[j] - Y[m]) < 0: u = -u
        rays[(j, l)] = u
    return p, rays

def wedge_mass(p, u1, u2, n=200001):
    t1, t2 = math.atan2(u1[1], u1[0]), math.atan2(u2[1], u2[0])
    if (t2 - t1) % (2 * math.pi) > math.pi: t1, t2 = t2, t1     # take the convex (<pi) wedge
    span = (t2 - t1) % (2 * math.pi); th = t1 + np.linspace(0, span, n)
    U = np.stack([np.cos(th), np.sin(th)], 1); a = U @ p
    inner = (1 - a * math.sqrt(2 * math.pi) * np.exp(a ** 2 / 2) * Phibar(a)) * math.exp(-p @ p / 2) / (2 * math.pi)
    return np.trapezoid(inner, th) if hasattr(np, "trapezoid") else np.trapz(inner, th)

def face_int(p, u):
    a = u @ p
    return math.exp(-(p @ p - a * a) / 2) / math.sqrt(2 * math.pi) * float(Phibar(a))

def masses(g):
    p, R = geom(g); out = []
    for j in range(3):
        us = [R[pr] for pr in PAIRS if j in pr]; out.append(wedge_mass(p, us[0], us[1]))
    return np.array(out), p, R

def Hmat(p, R):
    H = np.zeros((3, 3))
    for (j, l) in PAIRS:
        w = face_int(p, R[(j, l)]) / (2 * np.linalg.norm(Y[j] - Y[l])); H[j, l] = H[l, j] = -w
    H[np.diag_indices(3)] = -H.sum(1); return H

g = np.zeros(3)
for it in range(30):
    m, p, R = masses(g); H = Hmat(p, R); r = NU - m
    if np.abs(r).max() < 1e-12: break
    dg = np.linalg.pinv(H) @ r; g = g + dg - dg[2]
m, p, R = masses(g); H = Hmat(p, R)
Sig = np.diag(NU) - np.outer(NU, NU); Hp = np.linalg.pinv(H)
out = {"g": g.tolist(), "masses": m.tolist(), "p": p.tolist()}
for lab, fac in [("iid", 2.0), ("strat", 1.0)]:
    V = Hp @ (fac * Sig) @ Hp; Lam = 0.0
    for (j, l) in PAIRS:
        e = np.zeros(3); e[j], e[l] = 1, -1
        s2 = e @ V @ e / (4 * np.sum((Y[j] - Y[l]) ** 2)); Lam += s2 ** 1.5 * face_int(p, R[(j, l)])
    out[lab] = {"Lambda": Lam, "C_L": 4 / (3 * math.sqrt(2 * math.pi)) * Lam, "C_U": 4 / (3 * math.sqrt(math.pi)) * Lam}
out["rays"] = {f"{j}{l}": R[(j, l)].tolist() for j, l in PAIRS}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "p2_geometry.json"), "w"), indent=1)
