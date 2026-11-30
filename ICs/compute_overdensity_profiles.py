r"""Top-hat overdensity $\delta(<R)$ out to $25\,h^{-1}\,\mathrm{Mpc}$ about each
cluster's $z=4$ main-halo Lagrangian centre of mass, from The300 DM-only zoom ICs.

For every cluster this loads DM types 1--3 within $25\,h^{-1}\,\mathrm{Mpc}$ of
the centre, sorts particles by radius, and evaluates the enclosed mass on a grid
of radii:

    \delta(<R) = M(<R) / [(4/3)\pi R^3 \bar\rho] - 1,   \bar\rho = \Omega_m \rho_crit.

Output: overdensity_profiles_25Mpc.csv  (one row per cluster and radius).

Setup: create a venv and `pip install -r requirements.txt` (see README).
Usage (from this folder, venv active):
    python compute_overdensity_profiles.py \
        --ic-root /data1/300th_ICS_NEW/3k_7k \
        --centres progenitor_lagrangian_centres.csv \
        --workers 6
Add e.g.  --clusters Cluster_129  to run a single cluster (quick test).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from monsters_ic import RHO_CRIT_MSUN_H_MPC3, list_clusters, load_dm_about_centre

DM_PREFIX = "GADGET_DM_7k"
RADII = np.arange(1.0, 25.0 + 1e-9, 0.5)  # h^{-1} Mpc


def one_cluster(cluster, centre, ic_root):
    d = load_dm_about_centre(Path(ic_root) / cluster, DM_PREFIX, np.asarray(centre), RADII[-1])
    r, m = d["r_mpc_h"], d["mass_msun_h"]
    rho_bar = d["Omega0"] * RHO_CRIT_MSUN_H_MPC3
    order = np.argsort(r)
    r, m = r[order], m[order]
    cum = np.cumsum(m)
    rows = []
    for R in RADII:
        i = int(np.searchsorted(r, R, side="right"))
        mass = float(cum[i - 1]) if i else 0.0
        rows.append(dict(cluster=cluster, R_Mpc_h=float(R), N=i, mass_Msun_h=mass,
                         delta=mass / (4.0 / 3.0 * np.pi * R**3) / rho_bar - 1.0))
    return rows


def load_centres(path):
    df = pd.read_csv(path)
    return {str(r["cluster"]): (float(r["lagr_off_x"]), float(r["lagr_off_y"]),
                                float(r["lagr_off_z"])) for _, r in df.iterrows()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ic-root", default="/data1/300th_ICS_NEW/3k_7k")
    ap.add_argument("--centres", default="progenitor_lagrangian_centres.csv")
    ap.add_argument("--out", default="overdensity_profiles_25Mpc.csv")
    ap.add_argument("--clusters", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    centres = load_centres(a.centres)
    clusters = [c for c in (a.clusters or list_clusters(a.ic_root, DM_PREFIX)) if c in centres]
    out, done = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one_cluster, c, centres[c], a.ic_root): c for c in clusters}
        for f in as_completed(futs):
            done += 1
            try:
                out += f.result()
            except Exception as e:  # noqa: BLE001
                print("ERROR", futs[f], e, flush=True)
            if done % 10 == 0 or len(clusters) < 5:
                print(f"[{done}/{len(clusters)}]", flush=True)
    pd.DataFrame(out).sort_values(["cluster", "R_Mpc_h"]).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
