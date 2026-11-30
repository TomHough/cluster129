r"""Figure: top-hat overdensity $\delta(<R)$ vs radius out to $25\,h^{-1}\,\mathrm{Mpc}$
for all clusters, with Cluster 129 highlighted and its spherical-collapse
redshifts marked. Input: overdensity_profiles_25Mpc.csv (compute_overdensity_profiles.py).

Setup:  create a venv and `pip install -r requirements.txt` (see README).
Usage:  python plot_overdensity_vs_radius.py   (from this folder, venv active)
Output: overdensity_vs_radius_25Mpc.pdf
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cosmology as cosmo

CSV = "overdensity_profiles_25Mpc.csv"
OUT = "overdensity_vs_radius_25Mpc.pdf"
HIGHLIGHT = "Cluster_129"
Z_MARK = (6, 5, 4, 3, 2, 1)  # collapse redshifts marked on the Cluster 129 curve

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "pdf.fonttype": 42, "axes.linewidth": 0.8,
})


def mark_zcoll(ax, R, y, color):
    r"""Mark the outermost radius whose top-hat profile collapses at each z.

    The region inside R collapses by redshift z when its linear overdensity,
    grown to z, reaches the spherical barrier:
    $\delta(<R)\,D_{\rm ic}/D(z) = \delta_{\rm c}$.
    """
    for zc in Z_MARK:
        delta_thresh = cosmo.DELTA_C * cosmo.D_ic() / float(cosmo.D_z(zc))
        idx = np.flatnonzero(y >= delta_thresh)
        if len(idx) == 0 or idx[-1] == len(y) - 1:
            continue
        # Outermost radius whose enclosed delta still exceeds the threshold:
        # interpolate log R against delta across the bracketing pair R[i], R[i+1].
        # idx[-1] (rather than a plain np.interp over all R) is what selects the
        # outer crossing when delta(<R) is not strictly monotonic.
        i = idx[-1]
        r = float(np.exp(np.interp(delta_thresh,
                                   [y[i + 1], y[i]],
                                   [np.log(R[i + 1]), np.log(R[i])])))
        ax.plot([r], [delta_thresh], "o", color=color, ms=3.2, zorder=5)
        ax.annotate(rf"$z_{{\rm coll}}={zc}$", (r, delta_thresh), xytext=(3, 2),
                    textcoords="offset points", fontsize=6.5, color=color,
                    ha="left", va="bottom", zorder=6,
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])


def main():
    df = pd.read_csv(CSV)
    piv = df.pivot(index="cluster", columns="R_Mpc_h", values="delta")
    R = piv.columns.to_numpy(float)

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for name, row in piv.iterrows():
        if name != HIGHLIGHT:
            ax.plot(R, row.values, color="0.6", alpha=0.18, lw=0.5, rasterized=True, zorder=1)
    ax.fill_between(R, piv.quantile(0.16).values, piv.quantile(0.84).values,
                    color="C0", alpha=0.25, lw=0, zorder=2, label=r"16–84 per cent")
    ax.plot(R, piv.median().values, color="C0", lw=1.5, zorder=3, label="median")
    if HIGHLIGHT in piv.index:
        ax.plot(R, piv.loc[HIGHLIGHT].values, color="C3", lw=1.6, zorder=4, label="Cluster 129")
        mark_zcoll(ax, R, piv.loc[HIGHLIGHT].to_numpy(float), "C3")
    ax.axhline(0, color="k", lw=0.6, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(1, 25)
    ax.set_xticks([1, 2, 5, 10, 25])
    ax.set_xticklabels(["1", "2", "5", "10", "25"])
    ax.set_xlabel(r"$R\ [h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$\delta(<R)$")
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=300)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
