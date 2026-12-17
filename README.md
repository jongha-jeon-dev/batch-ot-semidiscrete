# Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case

Code, data and LaTeX source for the paper

> Jongha Jeon, *Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case*,
> arXiv:2612.01230.

Minibatch optimal transport couples $k$ source samples with $k$ target samples by solving a small assignment
problem. For a smooth log-concave source on $\mathbb{R}^d$ and a finitely supported target, the paper shows that
$k^{3/2}\,W_2^2(\bar\pi_k,\pi^\star)$ converges to an explicit constant, where $\bar\pi_k$ is the expected batch plan
and $\pi^\star$ the optimal plan. The scripts here produce the Monte Carlo checks of that limit (Tables 1 and 2,
Figures 1 and 3).

## Contents

| Path | What it is |
|---|---|
| `paper/` | LaTeX source (`main.tex`, `refs.bib`, `main.bbl`) and the figure PDFs |
| `data/` | Stored results used by the tables and figures |
| `code/d1_plan_rate_2d.py` | Rate of $W_2^2(\bar\pi_k,\pi^\star)$ in the symmetric 2-D model (Table 1, Fig. 3) |
| `code/p1_stratified.py` | Same model with stratified labels (Table 1) |
| `code/p2_geometry.py` | Population geometry and predicted constants of the asymmetric 2-D model |
| `code/p2_asym_mc.py` | Monte Carlo for the asymmetric 2-D model, i.i.d. and stratified labels (Table 1) |
| `code/d2_dual_certificate.py` | Numerical Kantorovich dual certificate for the lower bound (Table 2) |
| `code/d2_requad.py` | Corrected quadrature of the deterministic term of the certificate (Table 2) |
| `code/make_figs.py` | Figures 1 and 3 from `data/` |

## Requirements

Python 3.10 or later with `numpy`; `matplotlib` for the figures. Nothing else.

## Reproducing the results

Run from `code/`. Each script writes its result to `../data/`.

```
python p2_geometry.py                    # -> p2_geometry.json (needed by p2_asym_mc.py)
python d1_plan_rate_2d.py 20000          # -> d1_B20000.json
python p1_stratified.py                  # -> p1_stratified.json
python p2_asym_mc.py 20000               # -> p2_asym_B20000.json
python d2_dual_certificate.py pred       # model predictions only, no simulation
python d2_dual_certificate.py 1d         # -> d2_1d.json
python d2_dual_certificate.py 2d 40000   # -> d2_2d_B40000.json
python d2_requad.py                      # -> d2_requad.json
python make_figs.py                      # -> ../paper/figs/*.pdf
```

The numbers after the script names are the batches per value of $k$ used in the paper. The full Monte Carlo runs take
a long time on a laptop; a smaller number (for example `d1_plan_rate_2d.py 200`) gives a quick check with larger
standard errors. The seeds are fixed in the scripts.

## Building the paper

```
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## Citation

```
@misc{jeon2026batchot,
  author        = {Jeon, Jongha},
  title         = {Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case},
  year          = {2026},
  eprint        = {2612.01230},
  archivePrefix = {arXiv}
}
```

## License

The code in `code/` is released under the MIT License (see `LICENSE`). The paper in `paper/` is
© the author; all rights reserved.
