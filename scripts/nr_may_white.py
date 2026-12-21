# SPDX-License-Identifier: GPL-3.0-or-later
"""Repeats Table I of May & White, Phys. Rev. 141, 1232 (1966): do cold neutron spheres collapse or bounce?

    python nr_may_white.py ROW [CELLS [MASS_FACTOR]]      ROW 0..6, in the order of the table

Uniform spheres start at rest with 1e13 g/cm^3 and 3.64e18 erg/g.  Equation of state (i), P = 2/3 rho eps, is
reproduced exactly.  (ii) and (iii) change slope above rho*; here the cold pressure does so with the same limiting
exponents (14/13 and 2), which is close to theirs but not identical."""
import sys
import time

import numpy as np

from genrel import nr

U = nr.UNITS
#        eos    M       mu_max  R0 km   collapse  final  maximum density, g/cm^3
TABLE = [("i", 0.6890, 0.6999, 32.0, False, 6e14, 2e15), ("i", 0.8924, 0.9099, 34.88, False, 3e15, 1e16),
         ("i", 1.1024, 1.1285, 37.426, True, None, None), ("i", 1.6321, 1.6845, 42.656, True, None, None),
         ("ii", 0.8924, 0.9099, 34.88, True, None, None), ("iii", 1.1024, 1.1285, 37.426, False, 0.9e15, 3e15),
         ("iii", 1.3039, 1.3388, 39.58, True, None, None)]


def run(row, cells=1200, t_ms=3.7, mass_factor=1.0):
    """mass_factor scales the sphere's mass at fixed density and energy, to look for the dividing line."""
    kind, M, mu, R0, *_ = TABLE[row]
    R0 *= mass_factor ** (1 / 3)
    rho0, eps0, R = 1e13 / U.density, 3.64e18 / 2.99792458e10**2, R0 * 1e5 / U.length_cm
    K = 2 / 3 * eps0 / rho0 ** (2 / 3)
    if kind == "i":
        eos = nr.Eos.polytrope(K, 5 / 3)
    else:
        star, g2 = {"ii": (1.7e15, 14 / 13), "iii": (5e14, 2.0)}[kind]
        eos = nr.Eos.stiffening(K, 5 / 3, g2, star / U.density, 5 / 3)
    f = nr.grid(cells, 3 * R, 10.0, 0.7)
    fill = np.clip((np.minimum(f[1:], R) ** 3 - np.minimum(f[:-1], R) ** 3) / (f[1:] ** 3 - f[:-1] ** 3), 0, 1)
    rho = rho0 * fill
    ini = nr.Initial(eos, f, rho, np.where(fill > 0, eps0 if kind == "i" else 0.0, 0.0), np.zeros(cells), R)
    return nr.evolve(ini, t_ms * 1e-3 / U.time_s, 300, atmosphere=1e-8)


if __name__ == "__main__":
    row = int(sys.argv[1])
    a = time.time()
    s = run(row, int(sys.argv[2]) if len(sys.argv) > 2 else 1200, mass_factor=float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)
    h = s.history
    k = int(np.argmax(h["rho_c"]))
    print(f"row {row} {TABLE[row]} {sys.argv[2:]}\n   M {h['mass'][0]:.4f}  rest mass {h['baryon_mass'][0]:.4f}  status {s.status} at {s.t[-1] * U.time_s * 1e3:.3f} ms"
          f"  max {h['rho_c'][k] * U.density:.2e} at {h['t'][k] * U.time_s * 1e3:.3f} ms  last {h['rho_c'][-1] * U.density:.2e}"
          f"  min lapse {h['alpha_c'].min():.1e}  max 2m/r {np.max(2 * s.m / s.r):.3f}  {time.time() - a:.0f} s")
