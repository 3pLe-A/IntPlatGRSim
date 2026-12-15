# SPDX-License-Identifier: GPL-3.0-or-later
"""Write a gevolution run directory (settings + CLASS transfer functions) for the shared genrel cosmology.
gevolution (MIT) is run as a separate program.  Usage: cosmo_gevolution_setup.py RUNDIR GEVOLUTION_DIR NGRID BOX_h NSNAP [parabolic|elliptic]"""
import os, shutil, sys
import numpy as np
from genrel import CosmoParams, PerturbationOptions, Perturbations

run, gev, n, box, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
os.makedirs(run + "/output", exist_ok=True)
method = sys.argv[6] if len(sys.argv) > 6 else "parabolic"  # evolve B, or solve the momentum constraint
ZI = 100.0
p = CosmoParams()
p.set_radiation_from_Tcmb()
h = p.H0 / 100
o = PerturbationOptions()
o.cmb, o.transfers, o.gauge, o.zmax = False, True, "newtonian", ZI
o.kmax = max(60.0, 4 * np.pi * n / box) * h
t = Perturbations(p, o).transfer(ZI)
names = list(t)
with open(run + "/class_tk.dat", "w") as f:
    f.write("# Transfer functions at z = 100 from genrel (CLASS), Newtonian gauge, initial curvature = 1\n")
    f.write("#" + "".join(f"{i+1:>5d}:{x:<22s}" for i, x in enumerate(names)) + "\n")
    for row in zip(*(t[x] for x in names)):
        f.write(" ".join(f"{v:24.12e}" for v in row) + "\n")
shutil.copy(gev + "/sc1_crystal.dat", run)
z = np.exp(np.linspace(np.log(31), 0, ns)) - 1
z[-1] = 0
zs = ", ".join(f"{x:.4f}" for x in z)
assert n % 4 == 0
open(run + "/settings.ini", "w").write(f"""IC generator = basic
template file = sc1_crystal.dat
tiling factor = {n // 4}
Tk file = class_tk.dat
baryon treatment = blend
seed = 42
correct displacement = yes
k-domain = sphere
k_pivot = 0.05
A_s = {p.As}
n_s = {p.ns}
h = {h}
omega_b = {p.Obh2}
omega_cdm = {p.Om * h * h - p.Obh2}
T_cmb = {p.Tcmb}
N_ur = {p.Neff}
initial redshift = {ZI}
boxsize = {box}
Ngrid = {n}
Courant factor = 48.0
time step limit = 0.04
gravity theory = GR
vector method = {method}
output path = output/
generic file base = lcdm
snapshot file base = snap
snapshot redshifts = {zs}
snapshot outputs = phi, B, T00
Pk file base = pk
Pk redshifts = 30, 10, 3, 1, 0
Pk outputs = phi, B, chi, hij, delta
Pk bins = 256
""")
print("wrote", run, "columns", names)
