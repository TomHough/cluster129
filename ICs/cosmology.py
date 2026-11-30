r"""Linear growth factor for the MDPL2 / The300 (Planck 2013) cosmology.

Only the growth factor $D(z)$ is needed here: the overdensity figure marks the
radius where the top-hat profile crosses the spherical-collapse barrier at a
few redshifts, $\delta(<R)\,D_{\rm ic}/D(z) = \delta_{\rm c}$.
"""

from __future__ import annotations

import numpy as np

OMEGA_M = 0.307115
OMEGA_L = 0.692885
Z_IC = 120.0        # redshift of the ICs
DELTA_C = 1.686     # spherical-collapse linear barrier, \delta_c

_A_TAB = None
_D_TAB = None       # D(a) normalised to D(z=0) = 1
_DIC = None


def _E(a):
    return np.sqrt(OMEGA_M / a**3 + OMEGA_L)


def _init():
    r"""Tabulate the Heath growing mode $D(a) \propto E(a)\int_0^a da'/(a'^3 E^3)$."""
    global _A_TAB, _D_TAB
    if _A_TAB is not None:
        return
    a = np.geomspace(1.0e-5, 1.0, 8000)
    integ = 1.0 / (a**3 * _E(a) ** 3)
    da = np.diff(a)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * da)])
    dun = _E(a) * cum
    _A_TAB = a
    _D_TAB = dun / float(np.interp(1.0, a, dun))


def D_z(z):
    """Linear growth factor normalised to D(z=0) = 1."""
    _init()
    a = 1.0 / (1.0 + np.asarray(z, dtype=np.float64))
    out = np.interp(a, _A_TAB, _D_TAB)
    return float(out) if np.ndim(z) == 0 else out


def D_ic() -> float:
    global _DIC
    if _DIC is None:
        _DIC = float(D_z(Z_IC))
    return _DIC
