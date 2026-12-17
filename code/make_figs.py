"""Figures 1 and 3 of the paper. Reads ../data/*.json; writes ../paper/figs/*.pdf (and .png previews).
fig_concept : batch cell boundaries (simulated, seed 20261205) and the limiting assignment profile.
fig_numerics: stored simulation results against the predicted constants. No new Monte Carlo for this figure."""
import os, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "paper", "figs"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 9, "axes.linewidth": 0.6,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "xtick.labelcolor": INK, "ytick.labelcolor": INK, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
J = lambda f: json.load(open(os.path.join(RES, f)))

# ---------------------------------------------------------------- concept figure
ANG = np.deg2rad([90.0, 210.0, 330.0]); Y = np.stack([np.cos(ANG), np.sin(ANG)], 1)
PAIRS = [(0, 1), (0, 2), (1, 2)]

def solve_g(X, n):
    """Exact 3-label capacitated assignment (cost -2<x,y_j>); returns a dual vector (g1, g2, 0)."""
    k = len(X); C = -2.0 * X @ Y.T; n1, n2 = n[0], n[1]
    def inner(g1):
        m = np.minimum(C[:, 0] - g1, C[:, 2]); t = C[:, 1] - m
        p = np.partition(t, [n2 - 1, n2]); g2 = 0.5 * (p[n2 - 1] + p[n2])
        return np.argmin(C - np.array([g1, g2, 0.0]), 1), g2
    lo, hi = -50.0, 50.0
    for _ in range(200):
        g1 = 0.5 * (lo + hi); lab, g2 = inner(g1); c1 = int((lab == 0).sum())
        if c1 == n1: break
        if c1 < n1: lo = g1
        else: hi = g1
    assert (np.bincount(lab, minlength=3) == n).all()
    return np.array([g1, g2, 0.0])

def geom(g):
    A = np.array([2 * (Y[l] - Y[0]) for l in (1, 2)]); b = np.array([g[0] - g[l] for l in (1, 2)])
    p = np.linalg.solve(A, b); rays = []
    for j, l in PAIRS:
        m = 3 - j - l; d = Y[l] - Y[j]; u = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        if u @ (Y[j] - Y[m]) < 0: u = -u
        rays.append(u)
    return p, rays

def draw_cells(ax, g, **kw):
    p, rays = geom(g)
    for u in rays:
        ax.plot([p[0], p[0] + 6 * u[0]], [p[1], p[1] + 6 * u[1]], **kw)

def Phi(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))

rng = np.random.default_rng(20261205)
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.35), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for ax, k, tag in zip(axs[:2], (64, 1024), ("(a)", "(b)")):
    for _ in range(40):
        X = rng.standard_normal((k, 2)); n = rng.multinomial(k, [1 / 3] * 3)
        if min(n[1], k - n[1]) < 1: continue
        draw_cells(ax, solve_g(X, n), color=BLUE, lw=0.5, alpha=0.35, solid_capstyle="round")
    draw_cells(ax, np.zeros(3), color=INK, lw=1.3)
    ax.plot(Y[:, 0], Y[:, 1], "o", ms=4.5, color=INK, mec="white", mew=0.8, zorder=5)
    for j, off in enumerate([(0.12, 0.1), (-0.42, -0.34), (0.12, -0.34)]):
        ax.text(Y[j, 0] + off[0], Y[j, 1] + off[1], rf"$y_{j+1}$", fontsize=9, color=INK)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True)
    ax.set_title(rf"{tag}  $k={k}$", fontsize=9, loc="left", color=INK)
ax = axs[2]; z = np.linspace(-0.75, 0.75, 601); S = 1.9296   # s_F sqrt(k), equilateral i.i.d. configuration
for k, c in zip((64, 256, 1024), ("#9cc4f2", "#5a9fe8", "#1a5fb0")):
    s = S / math.sqrt(k); ax.plot(z, [1 - Phi(t / s) for t in z], color=c, lw=1.6, label=rf"$k={k}$")
ax.plot([-0.75, 0, 0, 0.75], [1, 1, 0, 0], color=INK, lw=1.0, ls=(0, (4, 2)))
ax.text(-0.72, 0.88, r"$\pi^\star$", fontsize=9, color=INK)
ax.legend(fontsize=7.5, loc="upper right", handlelength=1.4, borderaxespad=0.2, labelspacing=0.3)
ax.set_xlabel(r"signed distance $z$ to the face"); ax.set_ylabel(r"$\mathbb{P}(\mathrm{label}\ j)$")
ax.set_xlim(-0.75, 0.75); ax.set_ylim(-0.03, 1.03); ax.set_yticks([0, 0.5, 1]); ax.set_xticks([-0.5, 0, 0.5])
ax.set_title("(c)  profile across a face", fontsize=9, loc="left", color=INK)
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(OUT, "fig_concept.pdf")); fig.savefig(os.path.join(OUT, "fig_concept.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- numerics figure
CL, CU, CL_S = 2.2869, 3.2342, 2.2869 * 2 ** -1.5
d1 = J("d1_B20000.json")["summary"]; d2 = J("d2_2d_B40000.json"); rq = J("d2_requad.json")
p1 = J("p1_stratified.json"); p2 = J("p2_asym_B20000.json"); geo = J("p2_geometry.json")
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.45))

ax = axs[0]                                           # (a) decay of LB_k
ks = np.array([r["k"] for r in d1]); lb = np.array([r["LB"] for r in d1])
kk = np.array([12.0, 22000.0])
ax.loglog(kk, CL * kk ** -1.5, color=BLUE, lw=1.2)
ax.loglog(kk, lb[0] * (kk / ks[0]) ** -0.5, color=MUTED, lw=0.8, ls=(0, (4, 2)))
ax.loglog(kk, lb[0] * (kk / ks[0]) ** -2.0, color=MUTED, lw=0.8, ls=(0, (1, 2)))
ax.loglog(ks, lb, "o", ms=4.5, color=BLUE, mec="white", mew=0.8, zorder=5)
k3 = 16384; ax.loglog([k3], [d2[2]["LB"] / k3 ** 1.5], "o", ms=4.5, color=BLUE, mec="white", mew=0.8, zorder=5)
ax.text(900, 2.2e-2, r"$k^{-1/2}$", fontsize=8, color=INK); ax.text(110, 1.2e-5, r"$k^{-2}$", fontsize=8, color=INK)
ax.text(900, 4.5e-4, r"$C_Lk^{-3/2}$", fontsize=8, color=INK)
ax.set_xlabel(r"batch size $k$"); ax.set_ylabel(r"$\mathrm{LB}_k$"); ax.set_xlim(12, 22000)
ax.set_title("(a)  decay", fontsize=9, loc="left", color=INK)

ax = axs[1]                                           # (b) measured / predicted C_L
def eb(k, v, se, pred, color, filled, label, dx):
    k = np.array(k, float) * dx; v = np.array(v) / pred; se = np.array(se) / pred
    ax.errorbar(k, v, 2 * se, fmt="o" if filled else "s", ms=4.2, color=color, mfc=color if filled else "white",
                mec=color, mew=1.0, lw=0.8, capsize=0, label=label, zorder=5)
r = [x for x in d1 if x["k"] >= 256]
eb([x["k"] for x in r], [x["k15LB"] for x in r], [x["se_LB"] * x["k"] ** 1.5 for x in r], CL, BLUE, True, "equilateral, i.i.d.", 0.88)
eb([x["k"] for x in d2], [x["LB"] for x in d2], [x["se_LB"] for x in d2], CL, AQUA, True, "same, second run", 1.0)
eb([x["k"] for x in p1], [x["k15LB"] for x in p1], [x["k15seLB"] for x in p1], CL_S, BLUE, False, "equilateral, stratified", 1.14)
a = p2["iid"]["rows"]; eb([x["k"] for x in a], [x["k15LB"] for x in a], [x["k15se"] for x in a], geo["iid"]["C_L"], ORANGE, True, "asymmetric, i.i.d.", 1.30)
a = p2["strat"]["rows"]; eb([x["k"] for x in a], [x["k15LB"] for x in a], [x["k15se"] for x in a], geo["strat"]["C_L"], ORANGE, False, "asymmetric, stratified", 1.48)
ax.axhline(1, color=INK, lw=0.8); ax.set_xscale("log"); ax.set_ylim(0.93, 1.16); ax.set_xlim(170, 30000)
ax.set_xlabel(r"batch size $k$"); ax.set_ylabel(r"$k^{3/2}\mathrm{LB}_k\,/\,C_L$")
ax.legend(fontsize=6.3, loc="upper right", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
ax.set_title("(b)  constant", fontsize=9, loc="left", color=INK)

ax = axs[2]                                           # (c) dual certificate / C_U
CU1 = 1.6710855164206666
ax.axhline(1, color=INK, lw=0.8); ax.axhline(2 ** -0.5, color=MUTED, lw=0.8, ls=(0, (4, 2)))
ax.text(215, 1.012, r"$C_U$", fontsize=8, color=INK); ax.text(215, 0.72, r"$C_L=C_U/\sqrt{2}$", fontsize=8, color=INK)
k1 = [x["k"] for x in rq["1d"]]; ax.plot(k1, [x["dual"] / CU1 for x in rq["1d"]], "o-", ms=4.2, lw=1.0, color=ORANGE, mec="white", mew=0.8, label=r"$d=1$, certificate")
k2 = [x["k"] for x in rq["2d"]]
ax.plot(k2, [x["dual_model"] / CU for x in rq["2d"]], color=BLUE, lw=1.0, ls=(0, (4, 2)), label=r"$d=2$, model")
ax.errorbar(k2, [x["dual"] / CU for x in rq["2d"]], [2 * x["se_term1"] / CU for x in rq["2d"]], fmt="o", ms=4.2, color=BLUE, mec="white", mew=0.8, lw=0.8, label=r"$d=2$, certificate", zorder=5)
ax.set_xscale("log"); ax.set_xlim(180, 30000); ax.set_ylim(0.36, 1.06)
ax.set_xlabel(r"batch size $k$"); ax.set_ylabel(r"$k^{3/2}\,\mathrm{Dual}_k\,/\,C_U$")
ax.legend(fontsize=6.3, loc="lower right", handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)
ax.set_title("(c)  lower bound", fontsize=9, loc="left", color=INK)
fig.tight_layout(w_pad=0.8)
fig.savefig(os.path.join(OUT, "fig_numerics.pdf")); fig.savefig(os.path.join(OUT, "fig_numerics.png"), dpi=150); plt.close(fig)
print("ok")
