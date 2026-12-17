"""Numerical dual certificate for the lower bound (Table 2 of the paper). numpy only.
Numerical Kantorovich dual certificate: a rigorous (up to MC / quadrature error) LOWER bound for
W2^2(pi_bar_k, pi*), built from the 1-D model potentials in the normal coordinate (Sec. 4 of the paper).

  phi_j(x)  = sum_{faces F of L_j} k^-1 phibar_K(sqrt(k) z_F(x)) 1{<x,u_F> >= r_min}       (>= 0)
  psi~_j(x')= sum_F k^-1 psibar_K(sqrt(k) z_F(x')) 1{<x',u_F> >= r_plus}                    (<= phi_j^c)
  Dual_k    = sum_j [ int phi_j d alpha_j + int_{L_j} psi~_j d beta_j ]  <=  W2^2

modes:  pred  -> model predictions only (no simulation)
        1d    -> exact 1-D value (binomial formula, two atoms +-1)
        2d B  -> Monte Carlo in the 2-D equilateral model, B batches per k
"""
import os, sys, json, math, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")
erf = np.frompyfunc(math.erf, 1, 1)
Phi = lambda t: 0.5 * (1.0 + np.array(erf(np.asarray(t, dtype=float) / math.sqrt(2)), dtype=float))
phi = lambda t: np.exp(-np.asarray(t, dtype=float) ** 2 / 2) / math.sqrt(2 * math.pi)
JSTAR = 2 / (3 * math.sqrt(math.pi))


class Pot:
    """1-D model potentials for scale s and truncation K (in units of s)."""
    def __init__(self, s, K, h=2e-3):
        self.s, self.K = s, K
        self.CK = float(self.phibar(np.array([K * s]))[0])            # sup of truncated phibar
        self.reach = K * s + math.sqrt(self.CK)                        # psibar_K = 0 beyond |y| >= reach
        zg = np.arange(-K * s, K * s + h * s / 2, h * s)               # support grid of phibar_K
        pg = self._phibar_raw(zg)
        yg = np.arange(-self.reach, self.reach + h * s / 2, h * s)
        # psibar_K(y) = min( inf_{|z|<=Ks} (z-y)^2 - phibar(z),  dist(y, {|z|>Ks})^2 )
        psi = np.empty(len(yg))
        for i0 in range(0, len(yg), 512):
            y = yg[i0:i0 + 512, None]
            psi[i0:i0 + 512] = ((zg[None, :] - y) ** 2 - pg[None, :]).min(1)
        out = np.maximum(K * s - np.abs(yg), 0.0) ** 2
        self.yg, self.psig = yg, np.minimum(psi, out)
        self.h = h * s

    def _phibar_raw(self, z):
        t = np.asarray(z, dtype=float) / self.s
        return self.s ** 2 * ((t ** 2 + 1) * Phi(t) + t * phi(t))

    def phibar(self, z):
        z = np.asarray(z, dtype=float)
        return np.where(np.abs(z) <= self.K * self.s, self._phibar_raw(z), 0.0)

    def psibar(self, y):
        return np.interp(y, self.yg, self.psig, left=0.0, right=0.0)

    def v_model(self, k=None):
        """int phibar_K(z) P(sZ>z) w(z) dz + int_{y<=0} psibar_K(y) w(y) dy ; w = exp(-z^2/2k) if k given (2-D Gaussian fibre)."""
        z = np.arange(-self.K * self.s, self.K * self.s, self.h) + self.h / 2
        w = np.exp(-z ** 2 / (2 * k)) if k else 1.0
        t1 = np.sum(self.phibar(z) * (1 - Phi(z / self.s)) * w) * self.h
        y = np.arange(-self.reach, 0, self.h) + self.h / 2
        wy = np.exp(-y ** 2 / (2 * k)) if k else 1.0
        t2 = np.sum(self.psibar(y) * wy) * self.h
        return t1, t2


# ---------------------------------------------------------------- 2-D equilateral model
ANG = np.deg2rad([90.0, 210.0, 330.0]); Y = np.stack([np.cos(ANG), np.sin(ANG)], 1)
S2D = math.sqrt(96 * math.pi / 81)            # s_F sqrt(k), iid labels
CU_2D = 3 * (1 / (2 * math.sqrt(2 * math.pi))) * 2 * JSTAR * S2D ** 3
CL_2D = CU_2D / math.sqrt(2)
FACE = {}                                     # (j,l) -> (ray direction u, unit normal n pointing to cell l)
for j in range(3):
    for l in range(3):
        if j != l:
            u = Y[j] + Y[l]; u = u / np.linalg.norm(u)
            n = (Y[l] - Y[j]) / np.linalg.norm(Y[l] - Y[j])
            FACE[(j, l)] = (u, n)
tailmass = lambda r: 0.5 * math.erfc(r / math.sqrt(2))        # int_r^inf e^{-t^2/2}/sqrt(2 pi) dt
RMIN_FACTOR = 1.8                                             # r_min = 1.8 K s / sqrt(k): slabs of the two faces of a cell are disjoint


def geom2d(pot, k):
    rmin = RMIN_FACTOR * pot.K * pot.s / math.sqrt(k)
    rplus = rmin - math.sqrt(pot.CK) / math.sqrt(k)
    assert rplus > 0
    return rmin, rplus


def term2_2d(pot, k):
    """exact (quadrature) value of sum_j int psi~_j d beta_j, times k^{3/2}; integration over the half columns (a superset of L_j, valid since psi<=0)."""
    rmin, rplus = geom2d(pot, k)
    _, t2 = pot.v_model(k)
    return 6 * tailmass(rplus) / math.sqrt(2 * math.pi) * t2 * math.sqrt(2 * math.pi) / math.sqrt(2 * math.pi)


def term1_model_2d(pot, k):
    rmin, _ = geom2d(pot, k)
    t1, _ = pot.v_model(k)
    return 6 * tailmass(rmin) / math.sqrt(2 * math.pi) * t1


def phi_label(X, lab, pot, k):
    """phi_{lab_i}(X_i) * k  (i.e. in units of k^-1)."""
    rmin, _ = geom2d(pot, k); out = np.zeros(len(X)); sk = math.sqrt(k)
    for (j, l), (u, n) in FACE.items():
        m = lab == j
        if not m.any(): continue
        Xm = X[m]; r = Xm @ u; z = Xm @ n
        out[m] += np.where(r >= rmin, pot.phibar(sk * z), 0.0)
    return out


def run_2d(ks, B, pot_K, seed):
    sys.path.insert(0, HERE)
    from d1_plan_rate_2d import solve_batch, stats
    rng = np.random.default_rng(seed); res = []
    pot = Pot(S2D, pot_K)
    for k in ks:
        t0 = time.time(); o = np.zeros((B, 2)); bad = 0
        for b in range(B):
            X = rng.standard_normal((k, 2)); n = rng.multinomial(k, [1 / 3] * 3)
            lab, ok = solve_batch(X, n); bad += (not ok)
            o[b, 0] = phi_label(X, lab, pot, k).mean() * math.sqrt(k)     # k^{3/2} * (1/k) sum phi_j(X_i)
            o[b, 1] = stats(X, lab)[1] * k ** 1.5                          # k^{3/2} LB_k
        m = o.mean(0); se = o.std(0, ddof=1) / math.sqrt(B)
        t2 = term2_2d(pot, k); t1m = term1_model_2d(pot, k)
        row = {"k": k, "B": B, "bad": bad, "term1": m[0], "se_term1": se[0], "term1_model": t1m, "term2": t2,
               "dual": m[0] + t2, "dual_model": t1m + t2, "LB": m[1], "se_LB": se[1], "sec": time.time() - t0}
        res.append(row)
        print(f"k={k:6d} bad={bad} term1={m[0]:.4f}(±{se[0]:.4f}) model={t1m:.4f} term2={t2:.4f} "
              f"DUAL={row['dual']:.4f} model={row['dual_model']:.4f} | LB={m[1]:.4f}(±{se[1]:.4f}) [{row['sec']:.0f}s]", flush=True)
    return res


# ---------------------------------------------------------------- 1-D exact
def run_1d(ks, pot_K):
    from statistics import NormalDist
    lg = np.vectorize(math.lgamma); nd = NormalDist()
    M = 40000; u = (np.arange(M) + 0.5) / M
    xs = np.array([nd.inv_cdf(v) for v in u]); q = np.array([nd.cdf(v) for v in xs])
    s = math.sqrt(math.pi); pot = Pot(s, pot_K); res = []
    CU = 2 * (1 / math.sqrt(2 * math.pi)) * JSTAR * s ** 3
    for k in ks:
        j = np.arange(k + 1); pB = np.exp(lg(k + 1) - lg(j + 1) - lg(k - j + 1) + k * math.log(0.5))
        jj = np.arange(k)
        lp = lg(k) - lg(jj + 1) - lg(k - jj) + jj * np.log(q)[:, None] + (k - 1 - jj) * np.log1p(-q)[:, None]
        sf = np.cumsum(np.exp(lp)[:, ::-1], 1)[:, ::-1]; sf = np.concatenate([sf, np.zeros((M, 1))], 1)
        pplus = sf @ pB                                   # P(label +1 | x)
        sk = math.sqrt(k)
        # label -1 (atom at -1, cell x<0): outward normal coordinate z = x ; label +1: z = -x
        t1 = np.mean((1 - pplus) * pot.phibar(sk * xs) + pplus * pot.phibar(-sk * xs)) * sk      # k^{3/2} * k^-1 * E
        y = np.arange(-pot.reach, 0, pot.h) + pot.h / 2
        t2 = 2 * np.sum(pot.psibar(y) * np.exp(-(y / sk) ** 2 / 2) / math.sqrt(2 * math.pi)) * pot.h
        res.append({"k": k, "term1": float(t1), "term2": float(t2), "dual": float(t1 + t2), "CU": CU})
        print(f"1-D k={k:6d} term1={t1:.4f} term2={t2:.4f} DUAL={t1 + t2:.4f}  (C_U={CU:.4f}, C_L={CU / math.sqrt(2):.4f})", flush=True)
    return res


if __name__ == "__main__":
    mode = sys.argv[1]; K = 3.0
    if mode == "pred":
        for s, name in [(1.0, "s=1"), (S2D, "2-D s"), (math.sqrt(math.pi), "1-D s")]:
            p = Pot(s, K); t1, t2 = p.v_model()
            print(f"{name}: v_K/s^3 = {(t1 + t2) / s ** 3:.5f}  (J = {JSTAR:.5f}, ratio {(t1 + t2) / s ** 3 / JSTAR:.4f}), C_K = {p.CK:.4f}")
        p = Pot(S2D, K); print(f"2-D: C_U = {CU_2D:.4f}, C_L = {CL_2D:.4f}, sup phi_j * k = {p.CK:.3f} (needs <= 3k)")
        for k in [1024, 4096, 16384]:
            print(f"k={k}: r_min={geom2d(p, k)[0]:.4f} model term1={term1_model_2d(p, k):.4f} term2={term2_2d(p, k):.4f} dual_model={term1_model_2d(p, k) + term2_2d(p, k):.4f}")
    elif mode == "1d":
        r = run_1d([256, 1024, 4096], K); json.dump(r, open(os.path.join(OUT, "d2_1d.json"), "w"), indent=1)
    elif mode == "2d":
        B = int(sys.argv[2]); ks = [int(a) for a in sys.argv[3:]] or [1024, 4096, 16384]
        r = run_2d(ks, B, K, 20261204); json.dump(r, open(os.path.join(OUT, f"d2_2d_B{B}.json"), "w"), indent=1)
