r"""Self-contained reader for The300 dark-matter-only zoom ICs (GADGET-2 format I).

Everything ``compute_overdensity_profiles.py`` needs to go from the raw IC
files to particle offsets/masses about a chosen centre. No dependencies beyond
NumPy and the standard library.

Units
-----
Positions in the GADGET files are $\mathrm{kpc}/h$; masses are
$10^{10}\,M_\odot/h$.  Public functions below return offsets in
$\mathrm{kpc}/h$, radii in $h^{-1}\,\mathrm{Mpc}$ and masses in $M_\odot/h$.

Particle-type rule (identical everywhere)
-----------------------------------------
The zoom ICs store several mass resolutions as GADGET particle types:
  * type 1  : the high-resolution DM, always included (within the radial cut);
  * type 2  : next-coarser shell, included if present;
  * type 3  : coarser still, included only when type 2 is absent or its inner
              edge already falls inside the cut.
This keeps the enclosed mass correct without pulling in boundary coarse
particles that sit outside the analysis region.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

# --- physical constants -------------------------------------------------------
RHO_CRIT_MSUN_H_MPC3 = 2.775366272e11  # critical density, M_sun/h per (Mpc/h)^3
MASS_UNIT_MSUN_H = 1.0e10              # GADGET mass unit, 10^{10} M_sun/h
KPC_PER_MPC = 1000.0


# --- GADGET-2 format-I reader -------------------------------------------------
def _read_block(f):
    n = struct.unpack("<I", f.read(4))[0]
    data = f.read(n)
    n2 = struct.unpack("<I", f.read(4))[0]
    if n != n2 or len(data) != n:
        raise IOError(f"corrupt Fortran block: {n} vs {n2}, got {len(data)} bytes")
    return data


def _skip_block(f):
    n = struct.unpack("<I", f.read(4))[0]
    f.seek(n, 1)
    n2 = struct.unpack("<I", f.read(4))[0]
    if n != n2:
        raise IOError(f"corrupt Fortran skip: {n} vs {n2}")


def _parse_header(buf: bytes) -> dict:
    npart = struct.unpack_from("<6I", buf, 0)
    mass = struct.unpack_from("<6d", buf, 24)
    box, omega0, omega_l, hubble = struct.unpack_from("<dddd", buf, 128)
    return {"npart": npart, "mass": mass, "BoxSize": box,
            "Omega0": omega0, "OmegaLambda": omega_l, "HubbleParam": hubble}


def read_header(path) -> dict:
    with open(path, "rb") as f:
        return _parse_header(_read_block(f))


def read_positions_masses(path):
    r"""Return (header, pos[N,3] float32 $\mathrm{kpc}/h$, mass[N] float64 $M_\odot/h$)."""
    with open(path, "rb") as f:
        header = _parse_header(_read_block(f))
        n = int(sum(header["npart"]))
        pos = np.frombuffer(_read_block(f), dtype="<f4").reshape(n, 3).copy()
        _skip_block(f)  # velocities
        _skip_block(f)  # IDs
        n_mass = sum(header["npart"][t] for t in range(6) if header["mass"][t] == 0.0)
        mass_block = np.frombuffer(_read_block(f), dtype="<f4").copy() if n_mass else None
        masses = np.empty(n, dtype=np.float64)
        off = moff = 0
        for t in range(6):
            nt = header["npart"][t]
            if nt == 0:
                continue
            if header["mass"][t] == 0.0:
                masses[off:off + nt] = mass_block[moff:moff + nt]
                moff += nt
            else:
                masses[off:off + nt] = header["mass"][t]
            off += nt
    return header, pos, masses * MASS_UNIT_MSUN_H


# --- file discovery / per-type classification ---------------------------------
def classify_dm_files(cluster_dir: Path, dm_prefix: str) -> dict[int, list[Path]]:
    """Map GADGET particle type (1, 2, 3, ...) to the snapshot files holding it."""
    files = sorted(Path(cluster_dir).glob(f"{dm_prefix}.*"))
    if not files:
        raise FileNotFoundError(f"no {dm_prefix}.* under {cluster_dir}")
    by_type: dict[int, list[Path]] = {}
    for path in files:
        for t, n in enumerate(read_header(path)["npart"]):
            if n > 0:
                by_type.setdefault(t, []).append(path)
    return by_type


def list_clusters(ic_root: Path, dm_prefix: str) -> list[str]:
    return sorted(
        p.name for p in Path(ic_root).glob("Cluster_*")
        if p.is_dir() and any(p.glob(f"{dm_prefix}.*"))
    )


def _periodic(off: np.ndarray, box: float) -> np.ndarray:
    return (off + 0.5 * box) % box - 0.5 * box


def _load_type_files(paths, box_cen, box):
    offs, ms = [], []
    for path in paths:
        _h, pos, mass = read_positions_masses(path)
        offs.append(_periodic(pos.astype(np.float64) - box_cen, box))
        ms.append(mass)
    return np.concatenate(offs), np.concatenate(ms)


def _load_sphere_box_centre(cluster_dir, dm_prefix, r_max_mpc_h):
    r"""Types 1--3 (per the rule) within r_max of the box centre; offsets in $\mathrm{kpc}/h$."""
    by_type = classify_dm_files(cluster_dir, dm_prefix)
    if 1 not in by_type:
        raise FileNotFoundError(f"no type-1 particles under {cluster_dir} ({dm_prefix})")
    hdr = read_header(by_type[1][0])
    box = float(hdr["BoxSize"])
    omega0 = float(hdr["Omega0"])
    box_cen = np.array([box / 2.0] * 3)

    off1, m1 = _load_type_files(by_type[1], box_cen, box)
    r1 = np.sqrt((off1 * off1).sum(1)) / KPC_PER_MPC
    off_parts, m_parts = [off1[r1 <= r_max_mpc_h]], [m1[r1 <= r_max_mpc_h]]

    type2_rmin = np.nan
    if 2 in by_type:
        off2, m2 = _load_type_files(by_type[2], box_cen, box)
        r2 = np.sqrt((off2 * off2).sum(1)) / KPC_PER_MPC
        type2_rmin = float(r2.min())
        off_parts.append(off2[r2 <= r_max_mpc_h])
        m_parts.append(m2[r2 <= r_max_mpc_h])
    if 3 in by_type and (np.isnan(type2_rmin) or type2_rmin <= r_max_mpc_h):
        off3, m3 = _load_type_files(by_type[3], box_cen, box)
        r3 = np.sqrt((off3 * off3).sum(1)) / KPC_PER_MPC
        off_parts.append(off3[r3 <= r_max_mpc_h])
        m_parts.append(m3[r3 <= r_max_mpc_h])

    off = np.concatenate(off_parts)
    return off, np.concatenate(m_parts), box, omega0


def load_dm_about_centre(cluster_dir, dm_prefix, centre_mpc_h, r_max_mpc_h):
    r"""Types 1--3 within r_max of an arbitrary centre (offset from the box centre).

    Returns dict: offset_kpc_h (N,3, relative to the centre), r_mpc_h (N,),
    mass_msun_h (N,), $\Omega_0$.
    """
    cen = np.asarray(centre_mpc_h, dtype=np.float64).reshape(3)
    load_r = float(np.linalg.norm(cen)) + float(r_max_mpc_h) + 0.5
    off, mass, box, omega0 = _load_sphere_box_centre(cluster_dir, dm_prefix, load_r)
    off = _periodic(off - cen * KPC_PER_MPC, box)
    r = np.sqrt((off * off).sum(1)) / KPC_PER_MPC
    keep = r <= r_max_mpc_h
    return {"offset_kpc_h": off[keep], "r_mpc_h": r[keep].astype(np.float64),
            "mass_msun_h": mass[keep], "Omega0": omega0}
