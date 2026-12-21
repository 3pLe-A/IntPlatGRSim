# SPDX-License-Identifier: GPL-3.0-or-later
"""Collapse of an iron-core-like star: python nr_core_run.py GAMMA CELLS NEUTRINOS(0|1) T_END_S OUT.npz"""
import sys, time
import numpy as np
import genrel.nr as nr
U = nr.UNITS; c2 = 2.99792458e10**2; g = 4 / 3; Kg = 4.897e14 * U.density ** (g - 1) / c2; one = 1 / U.density
g1, N, nu, tend, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
s = nr.tov(nr.Eos.stiffening(Kg, g, 2.5, 2e14 * one, 1.5), 1e10 * one)
i = s.on_grid(N, r_max=1.5 * s.R, r_core=30., core_fraction=0.35)
i.eos = nr.Eos.stiffening(Kg * one ** (g - g1), g1, 2.5, 2e14 * one, 1.5)
a = time.time()
o = nr.evolve(i, tend / U.time_s, 600, atmosphere=1e-13, radiation=nr.Radiation.neutrinos() if nu else None)
h = o.history; k = np.argmax(h["rho_c"])
print(sys.argv[1:], "M", s.M, "R km", s.R * U.length_cm / 1e5, o.status, "steps", o.steps, "wall s", round(time.time() - a))
print("max rho %.3e at %.2f ms; last %.3e; mass %.6f -> %.6f; rest-mass drift %.1e; Lmax %.2e erg/s" % (
    h["rho_c"][k] * U.density, h["t"][k] * U.time_s * 1e3, h["rho_c"][-1] * U.density, h["mass"][0], h["mass"][-1],
    np.ptp(h["baryon_mass"]) / h["baryon_mass"][0], np.max(h["luminosity"]) * U.luminosity))
np.savez_compressed(out, r=o.r, **{q: getattr(o, q) for q in ("t", "rho", "eps_th", "v", "m", "alpha")}, **{"h_" + q: v for q, v in h.items()})
