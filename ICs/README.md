# Reproducing `overdensity_vs_radius_25Mpc`

Minimal, self-contained code to reproduce the figure
**`overdensity_vs_radius_25Mpc.pdf`**: the top-hat overdensity
$\delta(<R)$ out to $25\,h^{-1}\,\mathrm{Mpc}$ for all 324 clusters, with
Cluster 129 highlighted and its spherical-collapse redshifts marked.

Everything is measured in the The300 dark-matter-only zoom **initial
conditions** (GADGET-2 format, `GADGET_DM_7k`, $z = 120$), about each cluster's
**$z = 4$ main-halo Lagrangian centre of mass**. Planck/MDPL2 cosmology
($\Omega_{\rm m} = 0.307115$, $h = 0.6777$).

## Contents

| file | role |
|------|------|
| `requirements.txt`                  | Python dependencies for a fresh virtual environment |
| `plot_overdensity_vs_radius.py`     | CSV $\to$ `overdensity_vs_radius_25Mpc.pdf` |
| `cosmology.py`                      | linear growth factor $D(z)$, for the collapse-redshift marks |
| `overdensity_profiles_25Mpc.csv`    | **precomputed** $\delta(<R)$ table (one row per cluster and radius) |
| `compute_overdensity_profiles.py`   | ICs $\to$ `overdensity_profiles_25Mpc.csv` (only needed to rebuild the CSV) |
| `monsters_ic.py`                    | self-contained GADGET-2 reader used by the compute step (no extra deps) |
| `progenitor_lagrangian_centres.csv` | the 324 centres (`cluster, lagr_off_{x,y,z}`, offset from box centre in $h^{-1}\,\mathrm{Mpc}$) |

## Setup

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below assume this environment is active (`python` = the venv's
interpreter).

## Quick start (no initial conditions needed)

The $\delta(<R)$ table is shipped, so the figure regenerates immediately:

```bash
python plot_overdensity_vs_radius.py   # -> overdensity_vs_radius_25Mpc.pdf
```

## From scratch (needs the ICs)

With the IC tree available (default `/data1/300th_ICS_NEW/3k_7k`, each
`Cluster_XXX/` holding `GADGET_DM_7k.*`):

```bash
python compute_overdensity_profiles.py --ic-root <IC_ROOT> --workers 6
python plot_overdensity_vs_radius.py
```

Add `--clusters Cluster_129` to the compute script for a single-cluster test run.

## Method

For each cluster, DM particles (types 1--3, the high-resolution set) within
$25\,h^{-1}\,\mathrm{Mpc}$ of the centre are sorted by radius and the enclosed
mass is read off at $R = 1 \dots 25\,h^{-1}\,\mathrm{Mpc}$ in steps of $0.5$:

$$\delta(<R) = \frac{M(<R)}{\tfrac{4}{3}\pi R^3\,\bar\rho} - 1,
  \qquad \bar\rho = \Omega_{\rm m}\,\rho_{\rm crit}.$$

The marked points on the Cluster 129 curve are the outermost radii that have
collapsed by $z = 6,5,4,3,2,1$, i.e. where
$\delta(<R)\,D_{\rm ic}/D(z) = \delta_{\rm c} = 1.686$, with $D(z)$ the linear
growth factor from `cosmology.py`.
