# SPDX-License-Identifier: GPL-3.0-or-later
"""Reconstruct a binary's dynamics from posterior parameters and write a genrel
trajectory file for the movie renderer.

The two-body motion is the SEOBNRv5PHM effective-one-body (EOB) dynamics from
pySEOBNR (orbital separation, phase and orbital-plane / spin precession) up to
the merger; the remnant mass and spin come from the NRSur7dq4Remnant fit
(surfinBH); the far-zone strain field is built from the model's h_lm modes and
the ringdown frequencies are checked against Kerr quasinormal modes (qnm).
This is a PN/EOB reconstruction, not a full numerical-relativity evolution.
"""
from __future__ import annotations

import numpy as np

MSUN_S = 4.925490947641267e-06


def remnant(q, chi1, chi2, f_ref_omega=None):
    """Final mass (units of M) and dimensionless spin vector from NRSur7dq4Remnant."""
    import surfinBH
    fit = surfinBH.LoadFits("NRSur7dq4Remnant")
    qq = 1 / q if q < 1 else q  # surfinBH uses q = m1/m2 >= 1
    mf, chif, vf, *_ = fit.all(qq, np.asarray(chi1, float), np.asarray(chi2, float), omega0=f_ref_omega)
    return float(mf), np.asarray(chif, float)


def qnm_220(chif):
    """Kerr l=m=2, n=0 quasinormal frequency (M omega), via the qnm package."""
    import qnm
    seq = qnm.modes_cache(s=-2, l=2, m=2, n=0)
    omega, _, _ = seq(a=float(np.linalg.norm(chif)))
    return complex(omega)


def horizon_radius(m, chi):
    """Areal-ish display radius of a Kerr horizon r_+ = m (1 + sqrt(1 - chi^2))."""
    return m * (1 + np.sqrt(max(0.0, 1 - float(chi) ** 2)))


def write_reconstruction(path, *, title, times, pos1, pos2, m1, m2, chi1_t, chi2_t, t_merge, mf, chif, modes_t,
                         modes, inset=None, r_max=60.0):
    """Writes the genrel-trajectories HDF5 file (schema in include/genrel/io.hpp).

    times: animation time grid (M); pos1/pos2: (n, 3) positions (M); chi*_t: (n, 3) spins;
    modes: {(l, m): complex r h_lm / M on modes_t (M)}; inset: dict(t, data, model, t_unit, t_ref, label)."""
    import h5py
    import lal

    def sattr(obj, k, v):
        obj.attrs[k] = np.bytes_(v)

    n = len(times)
    pre = times <= t_merge
    with h5py.File(path, "w") as f:
        sattr(f, "format", "genrel-trajectories")
        f.attrs["schema_version"] = np.int32(1)
        sattr(f, "units", "geometric, G = c = 1, lengths and times in units of M")
        sattr(f, "coordinates", "centre-of-mass frame, z along the initial total angular momentum")
        sattr(f, "scenario", "gw_reconstruction")
        sattr(f, "title", title)
        sattr(f, "metric", "minkowski")
        f.attrs["M"] = 1.0
        f.attrs["a"] = 0.0
        root = f.create_group("trajectories")

        def traj(i, label, t, x, radius=None, vec=None):
            g = root.create_group(f"{i:05d}")
            sattr(g, "label", label)
            sattr(g, "kind", "timelike")
            sattr(g, "status", "time_limit")
            g.attrs["steps"] = np.int64(len(t))
            g.attrs["rejected_steps"] = np.int64(0)
            g.attrs["equatorial_crossings"] = np.int32(0)
            st = np.zeros((len(t), 8))
            st[:, 0] = t
            st[:, 1:4] = x
            g.create_dataset("state", data=st)
            g.create_dataset("invariants", data=np.zeros((len(t), 4)))
            if radius is not None:
                g.create_dataset("radius", data=np.asarray(radius, float).reshape(-1, 1))
            if vec is not None:
                v = np.asarray(vec, float)
                nv = np.linalg.norm(v, axis=1, keepdims=True)
                g.create_dataset("vector", data=v / np.where(nv > 0, nv, 1))

        r1 = horizon_radius(m1, np.linalg.norm(chi1_t[0]))
        r2 = horizon_radius(m2, np.linalg.norm(chi2_t[0]))
        traj(0, f"#7fb2ff Black hole 1: {m1:.2f} M", times[pre], pos1[pre], np.full(pre.sum(), r1), chi1_t[pre])
        traj(1, f"#ffb36b Black hole 2: {m2:.2f} M", times[pre], pos2[pre], np.full(pre.sum(), r2), chi2_t[pre])
        post = times >= t_merge
        rf = horizon_radius(mf, np.linalg.norm(chif))
        traj(2, f"#ffffff Remnant: {mf:.3f} M, chi_f = {np.linalg.norm(chif):.2f}", times[post],
             np.zeros((post.sum(), 3)), np.full(post.sum(), rf), np.tile(chif, (post.sum(), 1)))

        sg = f.create_group("strain_modes")
        keys = sorted(modes)
        sg.create_dataset("t", data=np.asarray(modes_t, float))
        sg.create_dataset("lm", data=np.array(keys, float))
        sg.create_dataset("re", data=np.array([np.real(modes[k]) for k in keys]))
        sg.create_dataset("im", data=np.array([np.imag(modes[k]) for k in keys]))
        sg.create_dataset("ylm_eq", data=np.array(
            [np.real(lal.SpinWeightedSphericalHarmonic(np.pi / 2, 0.0, -2, l, m)) for l, m in keys]))
        sg.attrs["r_max"] = float(r_max)
        if inset is not None:
            ig = f.create_group("inset")
            for k in ("t", "data", "model"):
                if k in inset:
                    ig.create_dataset(k, data=np.asarray(inset[k], float))
            if "curves" in inset:
                ig.create_dataset("curves", data=np.asarray(inset["curves"], float))
                sattr(ig, "curve_names", ";".join(inset["curve_names"]))
            ig.attrs["t_unit"] = float(inset["t_unit"])
            ig.attrs["t_ref"] = float(inset["t_ref"])
            sattr(ig, "label", inset.get("label", ""))
    return path
